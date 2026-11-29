namespace LinML.Catalog;

/// <summary>
/// Vendored Python ONNX tooling (onnxruntime + onnx) for model preparation steps
/// the managed ORT API does not cover, currently dynamic weight quantization.
/// The pinned wheels install with pip into <c>~/.local/linml-deps/py-deps</c> on
/// first use, and PYTHONPATH points the interpreter at them without touching the
/// user's site-packages.
/// </summary>
internal static class PythonOnnxTooling
{
    private const string InstallSubdirectory = "py-deps";
    private const string Sentinel = "onnxruntime/__init__.py";

    // Pinned to the ORT version LinML ships so the quantizer's model semantics
    // match the runtime that will execute the result.
    private const string OnnxRuntimePin = "onnxruntime==1.32.0";
    private const string OnnxPin = "onnx==1.23.2";

    private const string QuantizeDynamicScript =
        "import sys\n" +
        "from onnxruntime.quantization import quantize_dynamic, QuantType\n" +
        "quantize_dynamic(sys.argv[1], sys.argv[2], weight_type=QuantType.QInt8)\n";

    private static string InstallDirectory(string installRoot) => Path.Combine(installRoot, InstallSubdirectory);

    /// <summary>True once the pinned packages are fully vendored.</summary>
    internal static bool IsInstalled(string installRoot) =>
        File.Exists(Path.Combine(InstallDirectory(installRoot), Sentinel));

    /// <summary>
    /// Vendors the pinned packages on first use into a staging directory that is
    /// renamed into place only when the sentinel is present, like
    /// <see cref="GpuDependencyInstaller"/>. Returns the install directory.
    /// </summary>
    internal static async Task<string> EnsureInstalledAsync(string installRoot, CancellationToken cancellationToken)
    {
        string finalDir = InstallDirectory(installRoot);
        if (IsInstalled(installRoot))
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
            PipResult result = await GpuDependencyInstaller.RunPipAsync(args, cancellationToken).ConfigureAwait(false);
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

    /// <summary>
    /// Runs onnxruntime's dynamic int8 quantizer on the vendored packages.
    /// </summary>
    internal static async Task QuantizeDynamicAsync(
        string installRoot, string inputPath, string outputPath, CancellationToken cancellationToken)
    {
        string pyDeps = await EnsureInstalledAsync(installRoot, cancellationToken).ConfigureAwait(false);
        PipResult result = await GpuDependencyInstaller.RunProcessAsync(
            "python3",
            ["-c", QuantizeDynamicScript, inputPath, outputPath],
            cancellationToken,
            new Dictionary<string, string?> { ["PYTHONPATH"] = pyDeps }).ConfigureAwait(false);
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
