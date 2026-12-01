using System.Reflection;
using System.CommandLine;
using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace LinML.Cli.Commands;

/// <summary>
/// `linml probe` — execution-verified provider probing in a sacrificial child process.
/// Presence and registration prove nothing: an EP that loads can still die compiling or
/// executing. For each candidate provider this spawns `linml run` of an embedded tiny
/// fixture model as a child process, so a native crash kills only the child, then compares
/// the emitted output values against the fixture's expected outputs. Outcomes are cached
/// keyed by provider, ORT version, and runtime identity so repeat probes are cheap.
/// </summary>
public static partial class ProbeCommand
{
    private sealed record ProbeCacheEntry(
        string Status, string Detail, string? CompileStatus, string? CompileDetail, DateTimeOffset When);

    public static Command Create(Option<bool> jsonOption)
    {
        var command = new Command("probe", "Execution-verify providers in a sacrificial child process");

        var providerOption = new Option<string?>("--provider") { Description = "Probe only this provider (cpu, qnn, trt-rtx, cuda, openvino, migraphx)" };
        var noCacheOption = new Option<bool>("--no-cache") { Description = "Ignore cached outcomes and re-probe" };
        var timeoutOption = new Option<int>("--timeout-seconds") { Description = "Per-provider child process timeout", DefaultValueFactory = _ => 120 };
        command.Options.Add(providerOption);
        command.Options.Add(noCacheOption);
        command.Options.Add(timeoutOption);

        command.SetAction(parseResult =>
        {
            var only = parseResult.GetValue(providerOption);
            var noCache = parseResult.GetValue(noCacheOption);
            var timeoutSeconds = parseResult.GetValue(timeoutOption);
            var json = parseResult.GetValue(jsonOption);

            if (timeoutSeconds <= 0)
            {
                Console.Error.WriteLine("Error: --timeout-seconds must be greater than zero.");
                return 2;
            }

            string workDir = ExtractFixture();
            string model = Path.Combine(workDir, "model.onnx");
            string inputs = Path.Combine(workDir, "inputs.json");
            var (expected, expectedDisplay) = ReadExpected(Path.Combine(workDir, "expected-outputs.json"));

            string[] candidates = only is not null
                ? [only]
                : ["cpu", "qnn", "trt-rtx", "cuda", "openvino", "migraphx"];

            var results = new List<ProbeRow>();
            int failures = 0;
            foreach (string candidate in candidates)
            {
                var row = ProbeOne(candidate, model, inputs, expected, expectedDisplay, timeoutSeconds, noCache);
                results.Add(row);
                if (row.Status == "fail" || row.CompileStatus == "fail")
                {
                    failures++;
                }

                if (!json)
                {
                    Console.WriteLine($"{candidate,-10} {row.Status,-7} {row.Detail} | compile {row.CompileStatus,-11} {row.CompileDetail}");
                }
            }

            if (json)
            {
                Console.WriteLine(JsonSerializer.Serialize(results.Select(r => new
                {
                    provider = r.Provider,
                    status = r.Status,
                    detail = r.Detail,
                    compileStatus = r.CompileStatus,
                    compileDetail = r.CompileDetail,
                })));
            }

            return failures == 0 ? 0 : 1;
        });

        return command;
    }

    private sealed record ProbeRow(string Provider, string Status, string Detail, string CompileStatus, string CompileDetail);

    private static ProbeRow ProbeOne(
        string provider, string model, string inputs, double[] expected, string expectedDisplay, int timeoutSeconds, bool noCache)
    {
        // Invalidate verdicts cached before the child executable was resolved correctly.
        string fingerprint = $"{provider}|ort-probe-v6|{Environment.OSVersion.Platform}|{RuntimeInformation()}/{MachineArch()}|ort-{LinML.Catalog.PluginLibraryRegistry.OrtVersion}|ep-{EpBuildIdentity(provider)}|drv-{DriverVersion()}";
        string cachePath = CacheFilePath();
        var cache = LoadCache(cachePath);
        if (!noCache && cache.TryGetValue(fingerprint, out ProbeCacheEntry? hit)
            && hit.CompileStatus is not null)
        {
            return new ProbeRow(provider, hit.Status,
                $"cached ({hit.When:yyyy-MM-dd}): {hit.Detail}",
                hit.CompileStatus, $"cached ({hit.When:yyyy-MM-dd}): {hit.CompileDetail}");
        }

        var (status, detail) = RunChild(provider, model, inputs, expected, expectedDisplay, timeoutSeconds);
        // A provider the run leg rules not-applicable on this host has no meaningful
        // compile verdict either; attempting it only produces noise-level failures.
        var (compileStatus, compileDetail) = status == "skip"
            ? ("skip", "not applicable on this host")
            : CompileChild(provider, model, timeoutSeconds);
        cache[fingerprint] = new ProbeCacheEntry(status, detail, compileStatus, compileDetail, DateTimeOffset.UtcNow);
        if (!TrySaveCache(cachePath, cache))
        {
            detail += " (cache unavailable: read-only or unwritable cache directory)";
        }
        return new ProbeRow(provider, status, detail, compileStatus, compileDetail);
    }

    /// <summary>
    /// The compile leg of the verdict: runs `linml compile` in the same
    /// sacrificial-child model so an EP crash during compilation cannot take the
    /// probe down with it. The artifact lands in the default ep-context cache, so
    /// a successful probe also warms the AOT path for `linml run`.
    /// </summary>
    private static (string Status, string Detail) CompileChild(string provider, string model, int timeoutSeconds)
    {
        var psi = CreateChildStartInfo(model);
        psi.ArgumentList.Add("compile");
        psi.ArgumentList.Add("--model");
        psi.ArgumentList.Add(model);
        psi.ArgumentList.Add("--provider");
        psi.ArgumentList.Add(provider);
        psi.ArgumentList.Add("--json");

        using var process = new Process { StartInfo = psi };
        try
        {
            process.Start();
        }
        catch (Exception ex)
        {
            return ("skip", $"child launch failed: {ex.Message}");
        }

        var stdout = process.StandardOutput.ReadToEndAsync();
        var stderr = process.StandardError.ReadToEndAsync();
        if (!process.WaitForExit(TimeSpan.FromSeconds(timeoutSeconds)))
        {
            try { process.Kill(entireProcessTree: true); } catch (InvalidOperationException) { }
            return ("fail", $"child timed out after {timeoutSeconds}s (possible native hang)");
        }

        string outText = stdout.GetAwaiter().GetResult();
        string errText = stderr.GetAwaiter().GetResult();
        try
        {
            using var doc = JsonDocument.Parse(outText.Trim());
            JsonElement row = doc.RootElement[0];
            bool success = row.GetProperty("success").GetBoolean();
            bool unsupported = row.GetProperty("unsupported").GetBoolean();
            string detail = row.GetProperty("detail").GetString() ?? "";
            return (unsupported ? "unsupported" : success ? "pass" : "fail", detail);
        }
        catch (Exception ex) when (ex is JsonException or InvalidOperationException or ArgumentOutOfRangeException or KeyNotFoundException)
        {
            string reason = errText.Split('\n').FirstOrDefault(l => l.Contains("Error", StringComparison.Ordinal))?.Trim()
                ?? $"exit {process.ExitCode}, unparseable output";
            return ("fail", reason);
        }
    }

    private static ProcessStartInfo CreateChildStartInfo(string model)
    {
        string appHost = Path.Combine(AppContext.BaseDirectory, OperatingSystem.IsWindows() ? "linml.exe" : "linml");
        var psi = new ProcessStartInfo
        {
            FileName = appHost,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
            // ORT writes profiles into the child's working directory, so use the writable fixture directory.
            WorkingDirectory = Path.GetDirectoryName(model)!,
        };

        if (File.Exists(appHost))
        {
            return psi;
        }

        string? processPath = Environment.ProcessPath;
        string dotnetName = OperatingSystem.IsWindows() ? "dotnet.exe" : "dotnet";
        bool usingMuxer = string.Equals(Path.GetFileName(processPath), dotnetName, StringComparison.OrdinalIgnoreCase);
        var cliAssembly = typeof(ProbeCommand).Assembly;
        if (processPath is not null && !usingMuxer && System.Reflection.Assembly.GetEntryAssembly() == cliAssembly)
        {
            // A published apphost may have been renamed.
            psi.FileName = processPath;
            return psi;
        }

        // Framework-dependent builds can omit the apphost. ProcessPath can also be a test runner.
        psi.FileName = usingMuxer ? processPath! : Environment.GetEnvironmentVariable("DOTNET_HOST_PATH") ?? dotnetName;
        psi.ArgumentList.Add(cliAssembly.Location);
        return psi;
    }

    private static (string Status, string Detail) RunChild(string provider, string model, string inputs, double[] expected, string expectedDisplay, int timeoutSeconds)
    {
        var psi = CreateChildStartInfo(model);
        psi.ArgumentList.Add("run");
        psi.ArgumentList.Add("--model");
        psi.ArgumentList.Add(model);
        psi.ArgumentList.Add("--inputs");
        psi.ArgumentList.Add(inputs);
        psi.ArgumentList.Add("--provider");
        psi.ArgumentList.Add(provider);
        psi.ArgumentList.Add("--require-provider");
        psi.ArgumentList.Add("--profile");

        using var process = new Process { StartInfo = psi };
        try
        {
            process.Start();
        }
        catch (Exception ex)
        {
            return ("skip", $"child launch failed: {ex.Message}");
        }

        var stdout = process.StandardOutput.ReadToEndAsync();
        var stderr = process.StandardError.ReadToEndAsync();
        if (!process.WaitForExit(TimeSpan.FromSeconds(timeoutSeconds)))
        {
            try { process.Kill(entireProcessTree: true); } catch (InvalidOperationException) { }
            return ("fail", $"child timed out after {timeoutSeconds}s (possible native hang)");
        }

        string outText = stdout.GetAwaiter().GetResult();
        string errText = stderr.GetAwaiter().GetResult();

        // A native crash surfaces as a nonzero/negative exit or as the absence of the
        // success line; the parent survives either way because execution happened in the child.
        string outputLine = outText.Split('\n').FirstOrDefault(l => l.Contains("Output", StringComparison.Ordinal)) ?? string.Empty;
        if (outputLine.Length == 0)
        {
            string reason = errText.Split('\n').FirstOrDefault(l => l.Contains("Error", StringComparison.Ordinal))?.Trim()
                ?? $"exit {process.ExitCode}, no output line";
            if (reason.Contains("not available", StringComparison.OrdinalIgnoreCase)
                || reason.Contains("not applicable", StringComparison.OrdinalIgnoreCase)
                || reason.Contains("not vendored", StringComparison.OrdinalIgnoreCase)
                || reason.Contains("Failed to register", StringComparison.OrdinalIgnoreCase))
            {
                return ("skip", reason);
            }

            return ("fail", $"no output produced: {reason}");
        }

        double[] emitted = Numbers().Matches(outputLine)
            .Select(m => double.Parse(m.Value, CultureInfo.InvariantCulture))
            .ToArray();
        bool matches = emitted.Length >= expected.Length
            && expected.Select((w, i) => Math.Abs(emitted[i] - w) < 1e-6).All(ok => ok);
        string emittedText = string.Join(",", emitted.Select(v => v.ToString("G17")));
        string placementLine = outText.Split('\n')
            .FirstOrDefault(l => l.StartsWith("Placement:", StringComparison.Ordinal))?.Trim() ?? string.Empty;
        string placementSuffix = placementLine.Length > 0 ? "; " + placementLine["Placement:".Length..].Trim() : string.Empty;
        if (matches)
        {
            return ("pass", $"exit 0, output matches fixture ({expectedDisplay}){placementSuffix}");
        }

        return ("fail", $"output mismatch: got [{emittedText}], expected [{expectedDisplay}]");
    }

    private static string ExtractFixture()
    {
        // The extraction directory carries the assembly version so a new binary never
        // reuses stale fixture bytes left behind by an older one.
        var assembly = typeof(ProbeCommand).Assembly;
        string version = assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion
            ?? assembly.GetName().Version?.ToString()
            ?? "unknown";
        string dir = Path.Combine(Path.GetTempPath(), $"linml-probe-fixture-{version}");
        Directory.CreateDirectory(dir);
        foreach (string name in new[] { "model.onnx", "inputs.json", "expected-outputs.json" })
        {
            string target = Path.Combine(dir, name);
            if (File.Exists(target))
            {
                continue;
            }

            using Stream? resource = assembly.GetManifestResourceStream($"LinML.Cli.ProbeFixture.{name}")
                ?? throw new InvalidOperationException($"Embedded probe fixture {name} is missing.");
            using var file = File.Create(target);
            resource.CopyTo(file);
        }

        return dir;
    }

    private static (double[] Values, string Display) ReadExpected(string path)
    {
        // Fixture schema: tensors[] with name/shape/data; the probe compares the parsed
        // doubles directly. The display string is built separately so G17 formatting
        // never changes which values are compared.
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(path));
        JsonElement data = doc.RootElement.GetProperty("tensors")[0].GetProperty("data");
        var values = data.EnumerateArray().Select(v => v.GetDouble()).ToArray();
        return (values, string.Join(",", values.Select(v => v.ToString("G17"))));
    }

    // EP build identity: the vendored plugin library's size and write time, so
    // re-vendoring a different build invalidates cached verdicts. Built-in EPs
    // version with ORT itself, which the fingerprint already carries.
    private static string EpBuildIdentity(string provider)
    {
        try
        {
            var spec = LinML.Catalog.KnownPlugins.All.FirstOrDefault(k =>
                string.Equals(k.Id.Value, provider, StringComparison.Ordinal)
                || string.Equals(k.RegistrationName, provider, StringComparison.Ordinal));
            if (spec is null)
            {
                return "builtin";
            }

            string path = spec.LibraryPath(LinML.Catalog.ExecutionProviderCatalog.DefaultInstallRoot);
            if (!File.Exists(path))
            {
                return "absent";
            }

            var info = new FileInfo(path);
            return $"{info.Length}-{info.LastWriteTimeUtc.Ticks}";
        }
        catch
        {
            return "unknown";
        }
    }

    // NVIDIA driver version, probed once per process; driver upgrades invalidate
    // cached verdicts because EP behavior can change across driver branches.
    private static string DriverVersion()
    {
        if (_driverVersion is not null)
        {
            return _driverVersion;
        }

        try
        {
            var psi = new System.Diagnostics.ProcessStartInfo
            {
                FileName = "nvidia-smi",
                Arguments = "--query-gpu=driver_version --format=csv,noheader",
                RedirectStandardOutput = true,
                UseShellExecute = false,
                CreateNoWindow = true,
            };
            using var proc = System.Diagnostics.Process.Start(psi);
            if (proc is null)
            {
                return _driverVersion = "none";
            }

            if (!proc.WaitForExit(5000))
            {
                try { proc.Kill(); } catch { }
                return _driverVersion = "none";
            }

            string first = (proc.StandardOutput.ReadLine() ?? string.Empty).Trim();
            return _driverVersion = string.IsNullOrEmpty(first) ? "none" : first;
        }
        catch
        {
            return _driverVersion = "none";
        }
    }

    private static string? _driverVersion;

    // Honors XDG_CACHE_HOME like other Linux tooling; falls back to ~/.cache.
    private static string CacheFilePath() =>
        Path.Combine(
            Environment.GetEnvironmentVariable("XDG_CACHE_HOME") is { Length: > 0 } xdg
                ? xdg
                : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".cache"),
            "linml", "probe-cache.json");

    private static Dictionary<string, ProbeCacheEntry> LoadCache(string path)
    {
        try
        {
            if (File.Exists(path))
            {
                return JsonSerializer.Deserialize<Dictionary<string, ProbeCacheEntry>>(File.ReadAllText(path)) ?? new();
            }
        }
        catch (Exception ex) when (ex is JsonException or IOException or UnauthorizedAccessException)
        {
        }

        return new();
    }

    // Best-effort by design: on a read-only home or a read-only XDG_CACHE_HOME the
    // probe still runs and reports; only the caching is skipped.
    private static bool TrySaveCache(string path, Dictionary<string, ProbeCacheEntry> cache)
    {
        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            File.WriteAllText(path, JsonSerializer.Serialize(cache));
            return true;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or System.Security.SecurityException)
        {
            return false;
        }
    }

    private static string RuntimeInformation() => System.Runtime.InteropServices.RuntimeInformation.OSArchitecture.ToString();

    private static string MachineArch() => System.Runtime.InteropServices.RuntimeInformation.ProcessArchitecture.ToString();

    [GeneratedRegex(@"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")]
    private static partial Regex Numbers();
}
