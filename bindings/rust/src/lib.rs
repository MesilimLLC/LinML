//! Safe Rust bindings for `liblinml`, the C ABI of
//! [LinML](https://github.com/mesalimllc/LinML).
//!
//! The crate links against `liblinml.so`. Point the linker at it with the
//! `LINML_NATIVE_LIB_DIR` environment variable, or place `liblinml.so` in the
//! repository layout at `artifacts/native/linux-x64/` (the default). See
//! `build.rs` and `README.md`.
//!
//! Executables that depend on this crate also need the library at run time:
//! set `LD_LIBRARY_PATH` or an rpath in their own build script (`README.md`).

use std::ffi::{CStr, CString};
use std::fmt;
use std::os::raw::c_char;
use std::path::Path;
use std::ptr::NonNull;

use serde::{Deserialize, Serialize};

mod ffi {
    use super::*;

    extern "C" {
        pub fn linml_version() -> *const c_char;
        pub fn linml_last_error() -> *const c_char;
        pub fn linml_session_create(
            model_path: *const c_char,
            provider: *const c_char,
            ep_options_json: *const c_char,
            require_provider: std::os::raw::c_int,
        ) -> *mut std::ffi::c_void;
        pub fn linml_session_run(
            session: *mut std::ffi::c_void,
            inputs_json: *const c_char,
        ) -> *mut c_char;
        pub fn linml_session_provider(session: *mut std::ffi::c_void) -> *mut c_char;
        pub fn linml_session_free(session: *mut std::ffi::c_void);
        pub fn linml_string_free(s: *mut c_char);
    }
}

/// Errors returned by this crate.
#[derive(Debug)]
pub enum Error {
    /// The native library reported an error; carries its message.
    Native(String),
    /// JSON (de)serialization failed on our side.
    Json(serde_json::Error),
    /// A string argument contained an interior NUL byte.
    Nul(std::ffi::NulError),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Native(msg) => write!(f, "{msg}"),
            Error::Json(err) => write!(f, "JSON error: {err}"),
            Error::Nul(err) => write!(f, "string contains NUL: {err}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<serde_json::Error> for Error {
    fn from(err: serde_json::Error) -> Self {
        Error::Json(err)
    }
}
impl From<std::ffi::NulError> for Error {
    fn from(err: std::ffi::NulError) -> Self {
        Error::Nul(err)
    }
}

pub type Result<T> = std::result::Result<T, Error>;

fn last_error() -> String {
    // The pointer is valid only until the next linml_* call on this thread.
    unsafe {
        let ptr = ffi::linml_last_error();
        if ptr.is_null() {
            return "unknown linml error".to_string();
        }
        CStr::from_ptr(ptr).to_string_lossy().into_owned()
    }
}

/// Version of the linked liblinml, e.g. "linml/0.6.2+gabc123".
pub fn version() -> String {
    unsafe {
        let ptr = ffi::linml_version();
        if ptr.is_null() {
            return "unknown".to_string();
        }
        CStr::from_ptr(ptr).to_string_lossy().into_owned()
    }
}

/// An input tensor in the wire format shared with the CLI ({"name","type","shape","data"}).
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Tensor {
    pub name: String,
    #[serde(rename = "type")]
    pub dtype: String,
    pub shape: Vec<u64>,
    pub data: Vec<f64>,
}

impl Tensor {
    pub fn new(
        name: impl Into<String>,
        dtype: impl Into<String>,
        shape: Vec<u64>,
        data: Vec<f64>,
    ) -> Self {
        Self {
            name: name.into(),
            dtype: dtype.into(),
            shape,
            data,
        }
    }
}

#[derive(Serialize)]
struct Request<'a> {
    tensors: &'a [Tensor],
}

/// Result of one inference run.
#[derive(Debug, Clone, Deserialize)]
pub struct RunResult {
    #[serde(rename = "selectedProvider")]
    pub selected_provider: String,
    #[serde(rename = "requestedProvider")]
    pub requested_provider: Option<String>,
    #[serde(rename = "latencyMs")]
    pub latency_ms: f64,
    pub outputs: Vec<OutputTensor>,
}

/// An output tensor as emitted by `linml run --json` (note `dataType`, not `type`).
#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct OutputTensor {
    pub name: String,
    #[serde(rename = "dataType")]
    pub data_type: String,
    pub shape: Vec<u64>,
    pub data: Vec<f64>,
}

/// Session options; use [`SessionOptions::default`] for auto provider selection.
#[derive(Debug, Clone, Default)]
pub struct SessionOptions {
    /// Provider alias ("cpu", "cuda", "trt", "trt-rtx", "openvino", "migraphx", "qnn")
    /// or a raw EP name. `None` lets the selector choose.
    pub provider: Option<String>,
    /// Fail session creation instead of falling back when the provider is unavailable.
    pub require_provider: bool,
    /// EP options using CLI-style keys ("key" or "provider:key").
    pub ep_options: Vec<(String, String)>,
}

impl SessionOptions {
    pub fn provider(mut self, provider: impl Into<String>) -> Self {
        self.provider = Some(provider.into());
        self
    }
    pub fn require_provider(mut self) -> Self {
        self.require_provider = true;
        self
    }
    pub fn ep_option(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.ep_options.push((key.into(), value.into()));
        self
    }
}

/// An inference session. Not `Sync`-guarded by the library in a meaningful
/// way beyond what the runtime does internally; it is safe to move between
/// threads (`Send`) but callers should not call `run` concurrently on the
/// same session.
#[derive(Debug)]
pub struct Session {
    handle: NonNull<std::ffi::c_void>,
}

// The native session owns its ORT session; moving it between threads is fine.
unsafe impl Send for Session {}

impl Session {
    /// Create a session for `model_path`.
    pub fn new(model_path: impl AsRef<Path>, options: &SessionOptions) -> Result<Self> {
        let model = model_path.as_ref();
        let model_str = model
            .to_str()
            .ok_or_else(|| Error::Native("model path is not valid UTF-8".into()))?;
        let model_c = CString::new(model_str)?;
        let provider_c = match &options.provider {
            Some(p) if !p.is_empty() => Some(CString::new(p.as_str())?),
            _ => None,
        };
        let ep_json = if options.ep_options.is_empty() {
            None
        } else {
            let map: serde_json::Map<String, serde_json::Value> = options
                .ep_options
                .iter()
                .map(|(k, v)| (k.clone(), serde_json::Value::String(v.clone())))
                .collect();
            Some(CString::new(serde_json::to_string(&map)?)?)
        };

        let handle = unsafe {
            ffi::linml_session_create(
                model_c.as_ptr(),
                provider_c.as_ref().map_or(std::ptr::null(), |p| p.as_ptr()),
                ep_json.as_ref().map_or(std::ptr::null(), |p| p.as_ptr()),
                options.require_provider as std::os::raw::c_int,
            )
        };
        if handle.is_null() {
            return Err(Error::Native(last_error()));
        }
        Ok(Self {
            handle: NonNull::new(handle).expect("non-null checked"),
        })
    }

    /// The provider actually selected for this session.
    pub fn provider(&self) -> Result<String> {
        let ptr = unsafe { ffi::linml_session_provider(self.handle.as_ptr()) };
        if ptr.is_null() {
            return Err(Error::Native(last_error()));
        }
        let s = unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned();
        unsafe { ffi::linml_string_free(ptr) };
        Ok(s)
    }

    /// Raw JSON in, raw JSON out (same schema as `linml run`).
    pub fn run_json(&self, inputs_json: &str) -> Result<String> {
        let inputs = CString::new(inputs_json)?;
        let out = unsafe { ffi::linml_session_run(self.handle.as_ptr(), inputs.as_ptr()) };
        if out.is_null() {
            return Err(Error::Native(last_error()));
        }
        let s = unsafe { CStr::from_ptr(out) }
            .to_string_lossy()
            .into_owned();
        unsafe { ffi::linml_string_free(out) };
        Ok(s)
    }

    /// Typed convenience wrapper around [`Session::run_json`].
    pub fn run(&self, tensors: &[Tensor]) -> Result<RunResult> {
        let payload = serde_json::to_string(&Request { tensors })?;
        let raw = self.run_json(&payload)?;
        Ok(serde_json::from_str(&raw)?)
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        unsafe { ffi::linml_session_free(self.handle.as_ptr()) }
    }
}
