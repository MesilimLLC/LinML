using System.ComponentModel;

namespace LinML.Catalog;

/// <summary>
/// Vendored Python ONNX tooling (onnxruntime + onnx) for model preparation steps
/// the managed ORT API does not cover, currently dynamic weight quantization.
/// The pinned wheels install with pip into an interpreter-ABI-specific directory
/// under <c>~/.local/linml-deps/py-deps</c> on first use, and PYTHONPATH points
/// the interpreter at them without touching the user's site-packages.
/// </summary>
internal static class PythonOnnxTooling
{
    private const string InstallSubdirectory = "py-deps";
    private const string Sentinel = "onnxruntime/__init__.py";
    private const string PythonExecutable = "python3";

    private const string PythonAbiScript =
        "import hashlib, sys, sysconfig\n" +
        "abi = '|'.join((sys.implementation.name, sys.implementation.cache_tag or '', " +
        "sysconfig.get_config_var('SOABI') or '', sysconfig.get_platform()))\n" +
        "print(hashlib.sha256(abi.encode()).hexdigest())\n";

    // Pinned to the ORT version LinML ships so the quantizer's model semantics
    // match the runtime that will execute the result.
    private const string OnnxRuntimePin = "onnxruntime==1.32.0";
    private const string OnnxPin = "onnx==1.23.2";

    private const string QuantizeDynamicScript =
        "import sys\n" +
        "from onnxruntime.quantization import quantize_dynamic, QuantType\n" +
        "quantize_dynamic(sys.argv[1], sys.argv[2], weight_type=QuantType.QInt8)\n";

    private static readonly SemaphoreSlim InstallLock = new(1, 1);

    private static string InstallDirectory(string installRoot, string pythonAbi) =>
        Path.Combine(installRoot, InstallSubdirectory, pythonAbi);

    /// <summary>True once the pinned packages are fully vendored.</summary>
    internal static bool IsInstalled(string installRoot, string pythonAbi) =>
        File.Exists(Path.Combine(InstallDirectory(installRoot, pythonAbi), Sentinel));

    /// <summary>
    /// Vendors the pinned packages on first use into a staging directory that is
    /// renamed into place only when the sentinel is present, like
    /// <see cref="GpuDependencyInstaller"/>. Returns the install directory.
    /// </summary>
    internal static async Task<string> EnsureInstalledAsync(string installRoot, CancellationToken cancellationToken)
    {
        string pythonAbi = await GetPythonAbiAsync(cancellationToken).ConfigureAwait(false);
        string finalDir = InstallDirectory(installRoot, pythonAbi);

        await InstallLock.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            if (IsInstalled(installRoot, pythonAbi))
            {
                return finalDir;
            }

            Directory.CreateDirectory(Path.GetDirectoryName(finalDir)!);
            string stage = $"{finalDir}.partial-{Guid.NewGuid():N}";
            try
            {
                Directory.CreateDirectory(stage);
                var args = new List<string>
                {
                    "install", "--target", stage, "--no-input", "--disable-pip-version-check",
                    OnnxRuntimePin, OnnxPin,
                };
                PipResult result = await RunPythonPipAsync(args, cancellationToken).ConfigureAwait(false);
                if (result.ExitCode != 0)
                {
                    throw new InvalidOperationException(
                        $"pip install {OnnxRuntimePin} {OnnxPin} failed (exit {result.ExitCode}): {Tail(result.Output)}");
                }
                if (!File.Exists(Path.Combine(stage, Sentinel)))
                {
                    throw new InvalidOperationException(
                        $"pip install {OnnxRuntimePin} did not produce {Sentinel}.");
                }
                PluginInstaller.Promote(stage, finalDir, Sentinel);
                return finalDir;
            }
            finally
            {
                try
                {
                    if (Directory.Exists(stage))
                    {
                        Directory.Delete(stage, recursive: true);
                    }
                }
                catch (IOException)
                {
                }
                catch (UnauthorizedAccessException)
                {
                }
            }
        }
        finally
        {
            InstallLock.Release();
        }
    }

    private static async Task<string> GetPythonAbiAsync(CancellationToken cancellationToken)
    {
        PipResult result;
        try
        {
            result = await GpuDependencyInstaller.RunProcessAsync(
                PythonExecutable, ["-c", PythonAbiScript], cancellationToken).ConfigureAwait(false);
        }
        catch (Win32Exception ex)
        {
            throw new PipUnavailableException($"The '{PythonExecutable}' interpreter is required for ONNX quantization.", ex);
        }

        string? abi = result.Output
            .Split(Environment.NewLine, StringSplitOptions.RemoveEmptyEntries)
            .Select(line => line.Trim())
            .LastOrDefault(line => line.Length == 64 && line.All(c => c is >= '0' and <= '9' or >= 'a' and <= 'f'));
        if (result.ExitCode != 0 || abi is null)
        {
            throw new InvalidOperationException(
                $"Could not identify the '{PythonExecutable}' ABI (exit {result.ExitCode}): {Tail(result.Output)}");
        }

        return abi;
    }

    private static async Task<PipResult> RunPythonPipAsync(
        IReadOnlyList<string> args, CancellationToken cancellationToken)
    {
        PipResult pip3Result;
        try
        {
            pip3Result = await GpuDependencyInstaller.RunProcessAsync(
                "pip3", ["--python", PythonExecutable, .. args], cancellationToken).ConfigureAwait(false);
        }
        catch (Win32Exception)
        {
            return await RunPythonModulePipAsync(args, cancellationToken).ConfigureAwait(false);
        }

        // Older pip versions reject --python before starting an install. Retry
        // through the selected interpreter only for that compatibility failure;
        // preserve ordinary install errors and their diagnostics.
        return ShouldFallbackToPythonModule(pip3Result)
            ? await RunPythonModulePipAsync(args, cancellationToken).ConfigureAwait(false)
            : pip3Result;
    }

    internal static bool ShouldFallbackToPythonModule(PipResult result) =>
        result.ExitCode != 0 &&
        (result.Output.Contains("no such option: --python", StringComparison.OrdinalIgnoreCase) ||
         result.Output.Contains("unrecognized arguments: --python", StringComparison.OrdinalIgnoreCase));

    private static async Task<PipResult> RunPythonModulePipAsync(
        IReadOnlyList<string> args, CancellationToken cancellationToken)
    {
        try
        {
            return await GpuDependencyInstaller.RunProcessAsync(
                PythonExecutable, ["-m", "pip", .. args], cancellationToken).ConfigureAwait(false);
        }
        catch (Win32Exception ex)
        {
            throw new PipUnavailableException(
                $"Could not run pip for '{PythonExecutable}': neither 'pip3 --python' nor '{PythonExecutable} -m pip' is available.", ex);
        }
    }

    /// <summary>
    /// Runs onnxruntime's dynamic int8 quantizer on the vendored packages.
    /// </summary>
    internal static async Task QuantizeDynamicAsync(
        string installRoot, string inputPath, string outputPath, CancellationToken cancellationToken)
    {
        string pyDeps = await EnsureInstalledAsync(installRoot, cancellationToken).ConfigureAwait(false);
        string inheritedPythonPath = Environment.GetEnvironmentVariable("PYTHONPATH") ?? string.Empty;
        string pythonPath = string.IsNullOrEmpty(inheritedPythonPath)
            ? pyDeps
            : pyDeps + Path.PathSeparator + inheritedPythonPath;
        PipResult result = await GpuDependencyInstaller.RunProcessAsync(
            PythonExecutable,
            ["-c", QuantizeDynamicScript, inputPath, outputPath],
            cancellationToken,
            new Dictionary<string, string?> { ["PYTHONPATH"] = pythonPath }).ConfigureAwait(false);
        if (result.ExitCode != 0)
        {
            throw new InvalidOperationException(
                $"quantize_dynamic failed (exit {result.ExitCode}): {Tail(result.Output)}");
        }
        if (!File.Exists(outputPath))
        {
            throw new InvalidOperationException($"quantize_dynamic exited 0 but produced no {outputPath}.");
        }
    }

    private static string Tail(string output)
    {
        string trimmed = output.Trim();
        const int max = 600;
        return trimmed.Length <= max ? trimmed : "..." + trimmed[^max..];
    }
}
