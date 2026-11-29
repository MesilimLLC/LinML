using System.Runtime.InteropServices;

namespace LinML.Catalog;

/// <summary>
/// The CUDA variant of the TensorRT-RTX EP wheel to vendor: <c>cu13</c> when the NVIDIA driver
/// supports CUDA 13, <c>cu12</c> for drivers capped at CUDA 12. Resolved once per process by asking
/// the driver through <c>cuDriverGetVersion</c>, deliberately without <c>cuInit</c> so CUDA is never
/// initialized in-process just for the query. With no NVIDIA driver the default is cu13: the EP
/// cannot run either way, and cu13 is the variant current drivers take.
/// <c>LINML_TRT_RTX_CUDA_VARIANT=cu12|cu13</c> overrides detection.
/// </summary>
internal static class TensorrtRtxCudaVariant
{
    public const string OverrideEnvironmentVariable = "LINML_TRT_RTX_CUDA_VARIANT";

    private static readonly Lazy<string> Resolved = new(Resolve, LazyThreadSafetyMode.ExecutionAndPublication);

    public static string Current => Resolved.Value;

    private static string Resolve()
    {
        string? overrideValue = Environment.GetEnvironmentVariable(OverrideEnvironmentVariable);
        if (string.Equals(overrideValue, "cu12", StringComparison.OrdinalIgnoreCase))
        {
            return "cu12";
        }

        if (string.Equals(overrideValue, "cu13", StringComparison.OrdinalIgnoreCase))
        {
            return "cu13";
        }

        // aarch64 SBSA has only a cu13 build: NVIDIA does not publish cu12 for arm64,
        // so the variant question is x64-only.
        if (RuntimeInformation.ProcessArchitecture == Architecture.Arm64)
        {
            return "cu13";
        }

        int? driverCudaVersion = QueryDriverCudaVersion();
        if (driverCudaVersion is null)
        {
            return "cu13";
        }

        int major = driverCudaVersion.Value / 1000;
        return major >= 13 ? "cu13" : "cu12";
    }

    /// <summary>
    /// The driver's CUDA capability as the integer cuDriverGetVersion returns (13.4 is 13040),
    /// or null when no NVIDIA driver answers. Never initializes CUDA.
    /// </summary>
    internal static int? QueryDriverCudaVersion()
    {
        IntPtr library = IntPtr.Zero;
        try
        {
            if (!NativeLibrary.TryLoad("libcuda.so.1", out IntPtr lib) && !NativeLibrary.TryLoad("libcuda.so", out lib))
            {
                return null;
            }

            library = lib;
            if (!NativeLibrary.TryGetExport(library, "cuDriverGetVersion", out IntPtr export))
            {
                return null;
            }

            var getVersion = Marshal.GetDelegateForFunctionPointer<CuDriverGetVersionDelegate>(export);
            return getVersion(out int version) == 0 ? version : null;
        }
        catch (Exception ex) when (ex is DllNotFoundException or BadImageFormatException or EntryPointNotFoundException)
        {
            return null;
        }
        finally
        {
            if (library != IntPtr.Zero)
            {
                NativeLibrary.Free(library);
            }
        }
    }

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int CuDriverGetVersionDelegate(out int version);
}
