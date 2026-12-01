using System.Text.RegularExpressions;
using Xunit;

namespace LinML.Catalog.Tests;

/// <summary>
/// The C# catalog (<see cref="KnownPlugins"/>) and the shell scripts
/// (<c>scripts/fetch-ep-plugins.sh</c>, <c>scripts/env-gpu-deps.sh</c>) vendor
/// the same plugins into the same <c>~/.local/linml-deps</c> layout. Nothing
/// else ties the two together, so a pin bumped on one side only would silently
/// install different binaries, or make one side miss the other's install.
/// </summary>
public partial class ScriptPinAgreementTests
{
    private sealed record ScriptPin(string Function, string Url, string Sha256, string InstallSubdirectory, string? Version = null);

    private static string RepoRoot()
    {
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            if (File.Exists(Path.Combine(dir.FullName, "LinML.slnx")))
            {
                return dir.FullName;
            }
        }

        throw new InvalidOperationException("LinML.slnx not found above " + AppContext.BaseDirectory);
    }

    [GeneratedRegex(@"^(?<fn>fetch_[a-z0-9_]+)\(\)\s*\{(?<body>.*?)^\}", RegexOptions.Multiline | RegexOptions.Singleline)]
    private static partial Regex FetchFunction();

    [GeneratedRegex(@"local\s+(?<key>OUT|WHEEL_URL|WHEEL_SHA256|EP_VERSION)=""(?<value>[^""]+)""")]
    private static partial Regex LocalAssignment();

    private static List<ScriptPin> ReadFetchScriptPins()
    {
        string script = File.ReadAllText(Path.Combine(RepoRoot(), "scripts", "fetch-ep-plugins.sh"));
        var pins = new List<ScriptPin>();
        foreach (Match fn in FetchFunction().Matches(script))
        {
            var values = LocalAssignment().Matches(fn.Groups["body"].Value)
                .ToDictionary(m => m.Groups["key"].Value, m => m.Groups["value"].Value);
            if (values.TryGetValue("WHEEL_URL", out string? url))
            {
                const string depsPrefix = "$DEPS/";
                string outDir = values["OUT"];
                Assert.StartsWith(depsPrefix, outDir, StringComparison.Ordinal);
                pins.Add(new ScriptPin(fn.Groups["fn"].Value, url, values["WHEEL_SHA256"], outDir[depsPrefix.Length..], values.GetValueOrDefault("EP_VERSION")));
            }
        }

        return pins;
    }

    [Fact]
    public void FetchScript_PinsAreParsed()
    {
        // Guards the parser itself: if the script's shape changes and nothing
        // is parsed, the agreement test below would pass vacuously.
        List<ScriptPin> pins = ReadFetchScriptPins();

        Assert.Contains(pins, p => p.Function == "fetch_openvino");
        Assert.Contains(pins, p => p.Function == "fetch_trt_rtx");
        Assert.Contains(pins, p => p.Function == "fetch_migraphx");
        Assert.Contains(pins, p => p.Function == "fetch_trt_rtx_wsl2");
        Assert.Contains(pins, p => p.Function == "fetch_trt_rtx_arm64");
    }

    [Fact]
    public void EveryCatalogPlugin_MatchesTheFetchScriptPin()
    {
        List<ScriptPin> pins = ReadFetchScriptPins();

        foreach (PluginPackageSpec spec in KnownPlugins.All)
        {
            ScriptPin? pin = pins.SingleOrDefault(p => p.Url == spec.WheelUrl.ToString());
            Assert.True(pin is not null,
                $"{spec.Id} {spec.Version}: scripts/fetch-ep-plugins.sh has no fetch function for {spec.WheelUrl}.");
            Assert.Equal(spec.WheelSha256, pin.Sha256);
            Assert.Equal(spec.InstallSubdirectory.Replace('\\', '/'), pin.InstallSubdirectory);
        }
    }

    [Fact]
    public void TensorrtRtxPins_MatchTheFetchScript_ForBothArchitectures()
    {
        // KnownPlugins.All holds only the host's TensorRT-RTX wheel, so check each architecture's pin here
        // on every host: a pin bumped on one side only would install a different binary than the script.
        List<ScriptPin> pins = ReadFetchScriptPins();

        (string Function, PluginPackageSpec Spec)[] expected =
        [
            ("fetch_trt_rtx", KnownPlugins.TensorrtRtxLinuxX64),
            ("fetch_trt_rtx_arm64", KnownPlugins.TensorrtRtxLinuxArm64),
        ];

        foreach (var (function, spec) in expected)
        {
            ScriptPin? pin = pins.SingleOrDefault(p => p.Function == function);
            Assert.True(pin is not null, $"scripts/fetch-ep-plugins.sh has no {function}.");
            Assert.Equal(spec.WheelUrl.ToString(), pin.Url);
            Assert.Equal(spec.WheelSha256, pin.Sha256);
            Assert.Equal(spec.InstallSubdirectory.Replace('\\', '/'), pin.InstallSubdirectory);
        }
    }

    [Fact]
    public void EveryCatalogPlugin_IsWhereEnvScriptRegistersIt()
    {
        string env = File.ReadAllText(Path.Combine(RepoRoot(), "scripts", "env-gpu-deps.sh"));

        foreach (PluginPackageSpec spec in KnownPlugins.All)
        {
            string expected = "$DEPS/" + Path.Combine(spec.InstallSubdirectory, spec.LibraryFileName).Replace('\\', '/');
            Assert.True(env.Contains($"=\"{expected}\"", StringComparison.Ordinal),
                $"scripts/env-gpu-deps.sh does not register {spec.Id} at {expected}.");
        }
    }

    [Fact]
    public void EveryGpuDependency_MatchesTheSetupScriptPin()
    {
        string script = File.ReadAllText(Path.Combine(RepoRoot(), "scripts", "setup-gpu-deps.sh"));

        foreach (GpuDependencySpec spec in KnownGpuDependencies.All)
        {
            Assert.True(script.Contains($"\"{spec.PipPackage}\"", StringComparison.Ordinal),
                $"scripts/setup-gpu-deps.sh does not pin {spec.PipPackage} for {spec.Id}.");

            string sentinel = $"$DEPS/{spec.InstallSubdirectory}/{spec.SentinelLibrary.Replace('\\', '/')}";
            Assert.True(script.Contains(sentinel, StringComparison.Ordinal),
                $"scripts/setup-gpu-deps.sh does not check {sentinel} for {spec.Id}.");
        }
    }

    [Fact]
    public void EnvScript_RegistersTensorRtRtxForEachArchitecture()
    {
        // Each architecture's plugin directory is a literal path, so both appear whatever host runs the
        // test: the env script picks one with uname -m, and the pin-agreement loop only sees the host's pin.
        string env = File.ReadAllText(Path.Combine(RepoRoot(), "scripts", "env-gpu-deps.sh"));

        foreach (PluginPackageSpec spec in new[] { KnownPlugins.TensorrtRtxLinuxX64, KnownPlugins.TensorrtRtxLinuxArm64 })
        {
            string expected = "$DEPS/" + Path.Combine(spec.InstallSubdirectory, spec.LibraryFileName).Replace('\\', '/');
            Assert.Contains($"=\"{expected}\"", env, StringComparison.Ordinal);
        }
    }

    [Fact]
    public void EnvScript_RegistersOpenVinoUnderTheCatalogRegistrationName()
    {
        string env = File.ReadAllText(Path.Combine(RepoRoot(), "scripts", "env-gpu-deps.sh"));

        // LinML only recognises a registered plugin under its catalog name; the bare
        // "openvino" alias registers a library discovery cannot attribute.
        Assert.Contains($"LINML_EP_LIBRARIES=\"{KnownPlugins.OpenVino.RegistrationName}=$OPENVINO_EP", env, StringComparison.Ordinal);
    }

    [Fact]
    public void QnnPlugin_MatchesTheFetchScriptPin_AndTheEnvScript()
    {
        // QNN is aarch64-only and not in KnownPlugins.All, so the loops above skip it.
        PluginPackageSpec spec = KnownPlugins.Qnn;

        ScriptPin? pin = ReadFetchScriptPins().SingleOrDefault(p => p.Function == "fetch_qnn");

        Assert.True(pin is not null, "scripts/fetch-ep-plugins.sh has no fetch_qnn.");
        Assert.Equal(spec.WheelUrl.ToString(), pin.Url);
        Assert.Equal(spec.WheelSha256, pin.Sha256);
        Assert.Equal(spec.InstallSubdirectory.Replace('\\', '/'), pin.InstallSubdirectory);

        string env = File.ReadAllText(Path.Combine(RepoRoot(), "scripts", "env-gpu-deps.sh"));
        string expected = "$DEPS/" + Path.Combine(spec.InstallSubdirectory, spec.LibraryFileName).Replace('\\', '/');
        Assert.Contains($"QNN_EP=\"{expected}\"", env, StringComparison.Ordinal);
        Assert.Contains($"{spec.RegistrationName}=$QNN_EP", env, StringComparison.Ordinal);
    }

    [Fact]
    public void Wsl2TrtRtxVariant_MatchesTheFetchScriptPin()
    {
        // The opt-in WSL2 build is not in KnownPlugins.All (it is a drop-in for
        // trt-rtx, not a provider), so the loop above does not cover it.
        PluginPackageSpec spec = KnownPlugins.TensorrtRtxWsl2;

        ScriptPin? pin = ReadFetchScriptPins().SingleOrDefault(p => p.Function == "fetch_trt_rtx_wsl2");

        Assert.True(pin is not null, "scripts/fetch-ep-plugins.sh has no fetch_trt_rtx_wsl2.");
        Assert.Equal(spec.WheelUrl.ToString(), pin.Url);
        Assert.Equal(spec.WheelSha256, pin.Sha256);
        Assert.Equal(spec.InstallSubdirectory.Replace('\\', '/'), pin.InstallSubdirectory);
        Assert.DoesNotContain(KnownPlugins.All, p => p == spec);
        Assert.Equal(KnownPlugins.TensorrtRtx.RegistrationName, spec.RegistrationName);
    }

    [Fact]
    public void Wsl2TrtRtxVariant_VersionAgreesAcrossTheSpecScriptsAndReleaseUrl()
    {
        // Archives are pinned by sha256 and never overwritten, so a rebuilt .so must carry a new version in the
        // build script that emits it, the fetch script that vendors it and the catalog pin, and the release URL
        // names it. A bump in one place only would build, fetch or register something other than what was released.
        PluginPackageSpec spec = KnownPlugins.TensorrtRtxWsl2;
        string version = spec.Version;

        string build = File.ReadAllText(Path.Combine(RepoRoot(), "scripts", "build-trt-rtx-ep.sh"));
        Assert.Contains($"EP_VERSION=\"{version}\"", build, StringComparison.Ordinal);

        ScriptPin pin = ReadFetchScriptPins().Single(p => p.Function == "fetch_trt_rtx_wsl2");
        Assert.Equal(version, pin.Version);
        Assert.Equal(
            $"https://github.com/MesilimLLC/LinML/releases/download/ep-trt-rtx-wsl2-{version}/linml-trt-rtx-ep-{version}-linux-x64.zip",
            spec.WheelUrl.ToString());
    }

    [Fact]
    public void Wsl2TrtRtxVariant_FetchScriptReplacesAnInstallOfAnotherVersion()
    {
        // The skip-if-vendored check must look at the vendored version, not just at the library, or a host
        // that fetched 0.4.0-wsl2p1 would keep a library that needs a newer glibc than it has.
        string script = File.ReadAllText(Path.Combine(RepoRoot(), "scripts", "fetch-ep-plugins.sh"));
        Match fn = FetchFunction().Matches(script).Single(m => m.Groups["fn"].Value == "fetch_trt_rtx_wsl2");

        Assert.Contains("build-info.json", fn.Groups["body"].Value, StringComparison.Ordinal);
        Assert.Contains("$EP_VERSION", fn.Groups["body"].Value, StringComparison.Ordinal);
    }

    [Fact]
    public void Wsl2TrtRtxVariant_CatalogChecksTheVendoredVersionInBuildInfo()
    {
        Assert.Equal("build-info.json", KnownPlugins.TensorrtRtxWsl2.VersionManifestFile);
        // The stock wheel and the other plugins carry no such manifest; theirs is a plain presence check.
        Assert.All(KnownPlugins.All, p => Assert.Null(p.VersionManifestFile));
    }

    [Fact]
    public void Wsl2TrtRtxVariant_MinimumGlibcIsTheFloorTheBuildGateEnforces()
    {
        // The catalog refuses a host older than the build is allowed to need, so the two must name one number.
        string gate = File.ReadAllText(Path.Combine(RepoRoot(), "scripts", "check-elf-floor.sh"));
        Match floor = Regex.Match(gate, @"MAX_GLIBC=""\$\{MAX_GLIBC:-(?<v>[0-9.]+)\}""");

        Assert.True(floor.Success, "scripts/check-elf-floor.sh has no MAX_GLIBC default.");
        Assert.Equal(Version.Parse(floor.Groups["v"].Value), KnownPlugins.TensorrtRtxWsl2.MinimumGlibc);
    }
}
