using LinML.Catalog;
using LinML.Cli;
using LinML.Contracts;
using Xunit;

namespace LinML.Cli.Tests;

/// <summary>
/// Tests for ProviderArgs: provider aliases, EP library and EP option parsing.
/// </summary>
[Collection("WslProbe")]
public class ProviderArgsTests : IDisposable
{
    // A shell that sourced scripts/env-gpu-deps.sh inherits real plugin mappings; each test
    // starts without them (tests that need one set it) so results do not depend on the host.
    private readonly string? _inheritedEpLibraries = Environment.GetEnvironmentVariable(ProviderArgs.EpLibrariesEnvVar);

    public ProviderArgsTests() => Environment.SetEnvironmentVariable(ProviderArgs.EpLibrariesEnvVar, null);

    public void Dispose() => Environment.SetEnvironmentVariable(ProviderArgs.EpLibrariesEnvVar, _inheritedEpLibraries);

    [Theory]
    [InlineData("cpu", "CPUExecutionProvider")]
    [InlineData("cuda", "CUDAExecutionProvider")]
    [InlineData("trt", "TensorrtExecutionProvider")]
    [InlineData("tensorrt", "TensorrtExecutionProvider")]
    [InlineData("trt-rtx", "NvTensorRTRTXExecutionProvider")]
    [InlineData("tensorrt-rtx", "NvTensorRTRTXExecutionProvider")]
    [InlineData("nvtensort-rtx", "NvTensorRTRTXExecutionProvider")]
    [InlineData("openvino", "OpenVINOExecutionProvider")]
    [InlineData("ov", "OpenVINOExecutionProvider")]
    [InlineData("qnn", "QNNExecutionProvider")]
    [InlineData("migraphx", "MIGraphXExecutionProvider")]
    [InlineData("amd", "MIGraphXExecutionProvider")]
    [InlineData("CUDAExecutionProvider", "CUDAExecutionProvider")] // raw EP name
    [InlineData(" NvTensorRTRTXExecutionProvider ", "NvTensorRTRTXExecutionProvider")] // raw, trimmed
    public void ParseProvider_KnownAliases_MapToEpNames(string input, string expected)
    {
        Assert.Equal(expected, ProviderArgs.ParseProvider(input)?.Value);
    }

    [Fact]
    public void ParseProvider_NullOrEmpty_ReturnsNull()
    {
        Assert.Null(ProviderArgs.ParseProvider(null));
        Assert.Null(ProviderArgs.ParseProvider(""));
        Assert.Null(ProviderArgs.ParseProvider("   "));
    }

    [Fact]
    public void ParseProvider_UnknownAlias_Throws()
    {
        Assert.Throws<ArgumentException>(() => ProviderArgs.ParseProvider("tpu"));
    }

    [Fact]
    public void ParseEpLibraries_ArgsAndEnvVar_Merged()
    {
        const string envVar = ProviderArgs.EpLibrariesEnvVar;
        var original = Environment.GetEnvironmentVariable(envVar);
        try
        {
            Environment.SetEnvironmentVariable(envVar, "fromenv=/libs/env.so");
            var result = ProviderArgs.ParseEpLibraries(["fromcli=/libs/cli.so"]);

            Assert.Equal("/libs/env.so", result["fromenv"]);
            Assert.Equal("/libs/cli.so", result["fromcli"]);
        }
        finally
        {
            Environment.SetEnvironmentVariable(envVar, original);
        }
    }

    [Fact]
    public void ParseEpLibraries_MultipleEnvEntries_SemicolonSeparated()
    {
        const string envVar = ProviderArgs.EpLibrariesEnvVar;
        var original = Environment.GetEnvironmentVariable(envVar);
        try
        {
            Environment.SetEnvironmentVariable(envVar, "a=/x/a.so;b=/y/b.so");
            var result = ProviderArgs.ParseEpLibraries([]);

            Assert.Equal(2, result.Count);
            Assert.Equal("/x/a.so", result["a"]);
            Assert.Equal("/y/b.so", result["b"]);
        }
        finally
        {
            Environment.SetEnvironmentVariable(envVar, original);
        }
    }

    [Fact]
    public void ResolveEpLibraries_SkipMalformed_KeepsValidEnvEntries()
    {
        const string envVar = ProviderArgs.EpLibrariesEnvVar;
        var original = Environment.GetEnvironmentVariable(envVar);
        try
        {
            Environment.SetEnvironmentVariable(envVar, "not-a-mapping;fromenv=/libs/env.so");

            // Catalog registration tolerates a malformed entry so one bad mapping cannot hide the others.
            var tolerant = ProviderArgs.ResolveEpLibraries([], skipMalformed: true);
            Assert.Equal("/libs/env.so", tolerant["fromenv"]);

            // The run path still reports it.
            Assert.Throws<ArgumentException>(() => ProviderArgs.ResolveEpLibraries([]));
        }
        finally
        {
            Environment.SetEnvironmentVariable(envVar, original);
        }
    }

    [Fact]
    public void ParseEpLibraries_BadFormat_Throws()
    {
        Assert.Throws<ArgumentException>(() => ProviderArgs.ParseEpLibraries(["no-equals-sign"]));
    }

    [Fact]
    public void ParseEpOptions_KeyValuePairs_Parsed()
    {
        var result = ProviderArgs.ParseEpOptions(["trt_fp16_enable=1", "device_type=CPU"]);

        Assert.Equal("1", result["trt_fp16_enable"]);
        Assert.Equal("CPU", result["device_type"]);
    }

    [Fact]
    public void ParseEpOptions_ValueMayContainEquals()
    {
        var result = ProviderArgs.ParseEpOptions(["load_config={\"CPU\":{}}\"="]);
        Assert.True(result.ContainsKey("load_config"));
    }

    [Fact]
    public void ParseEpOptions_BadFormat_Throws()
    {
        Assert.Throws<ArgumentException>(() => ProviderArgs.ParseEpOptions(["no-equals"]));
        Assert.Throws<ArgumentException>(() => ProviderArgs.ParseEpOptions(["=novalue"]));
    }

    [Fact]
    public void OptionsForProvider_GlobalKeys_ApplyToAllProviders()
    {
        var options = ProviderArgs.ParseEpOptions(["device_id=0"]);

        Assert.Equal("0", ProviderArgs.OptionsForProvider(options, ProviderId.Cuda)["device_id"]);
        Assert.Equal("0", ProviderArgs.OptionsForProvider(options, ProviderId.Tensorrt)["device_id"]);
        Assert.Equal("0", ProviderArgs.OptionsForProvider(options, ProviderId.Cpu)["device_id"]);
    }

    [Fact]
    public void OptionsForProvider_PrefixedKeys_OnlyMatchingProvider()
    {
        var options = ProviderArgs.ParseEpOptions(
            ["trt:trt_fp16_enable=1", "cuda:device_id=0", "global_key=x"]);

        var trt = ProviderArgs.OptionsForProvider(options, ProviderId.Tensorrt);
        Assert.Equal("1", trt["trt_fp16_enable"]);   // prefix stripped
        Assert.Equal("x", trt["global_key"]);        // global included
        Assert.False(trt.ContainsKey("device_id"));  // cuda-scoped excluded

        var cuda = ProviderArgs.OptionsForProvider(options, ProviderId.Cuda);
        Assert.Equal("0", cuda["device_id"]);
        Assert.False(cuda.ContainsKey("trt_fp16_enable"));

        var cpu = ProviderArgs.OptionsForProvider(options, ProviderId.Cpu);
        Assert.False(cpu.ContainsKey("trt_fp16_enable"));
        Assert.False(cpu.ContainsKey("device_id"));
        Assert.Equal("x", cpu["global_key"]);
    }

    [Fact]
    public void OptionsForProvider_FullEpNamePrefix_Matches()
    {
        var options = ProviderArgs.ParseEpOptions(
            ["TensorrtExecutionProvider:trt_fp16_enable=1",
             "NvTensorRTRTXExecutionProvider:enable_cuda_graph=1"]);

        var trt = ProviderArgs.OptionsForProvider(options, ProviderId.Tensorrt);
        Assert.Equal("1", trt["trt_fp16_enable"]);
        Assert.False(trt.ContainsKey("enable_cuda_graph"));

        var rtx = ProviderArgs.OptionsForProvider(options, ProviderId.TensorrtRtx);
        Assert.Equal("1", rtx["enable_cuda_graph"]);
        Assert.False(rtx.ContainsKey("trt_fp16_enable"));
    }

    [Fact]
    public void OptionsForProvider_PrefixMatching_IsCaseInsensitive()
    {
        var options = ProviderArgs.ParseEpOptions(["TRT:trt_fp16_enable=1"]);
        var trt = ProviderArgs.OptionsForProvider(options, ProviderId.Tensorrt);
        Assert.Equal("1", trt["trt_fp16_enable"]);
    }

    [Fact]
    public void OptionsForProvider_AliasAndEpName_AreEquivalent()
    {
        var byAlias = ProviderArgs.OptionsForProvider(
            ProviderArgs.ParseEpOptions(["tensorrt:trt_fp16_enable=1"]), ProviderId.Tensorrt);
        var byEpName = ProviderArgs.OptionsForProvider(
            ProviderArgs.ParseEpOptions(["TensorrtExecutionProvider:trt_fp16_enable=1"]), ProviderId.Tensorrt);

        Assert.Equal(byAlias, byEpName);
    }

    [Fact]
    public void EnsureEpLibrariesRegistered_MissingFile_Throws()
    {
        Assert.Throws<ArgumentException>(() =>
            ProviderArgs.EnsureEpLibrariesRegistered(
                new Dictionary<string, string> { ["bogus"] = "/nonexistent/libbogus.so" }));
    }

    [Fact]
    public void RegisterEpLibraries_InheritedFailure_IsSkippedWithWarning()
    {
        var warnings = new StringWriter();

        var registered = ProviderArgs.RegisterEpLibraries(
            new Dictionary<string, string> { ["bogus"] = "/nonexistent/libbogus.so" },
            epLibraryArgs: [],
            warnings: warnings);

        Assert.Empty(registered);
        Assert.Contains("skipping EP plugin library 'bogus'", warnings.ToString());
    }

    [Fact]
    public void RegisterEpLibraries_ExplicitFailure_Throws()
    {
        Assert.Throws<ArgumentException>(() =>
            ProviderArgs.RegisterEpLibraries(
                new Dictionary<string, string> { ["bogus"] = "/nonexistent/libbogus.so" },
                epLibraryArgs: ["bogus=/nonexistent/libbogus.so"]));
    }

    [Fact]
    public void RegisterEpLibraries_RequiredProviderFailure_Throws()
    {
        Assert.Throws<ArgumentException>(() =>
            ProviderArgs.RegisterEpLibraries(
                new Dictionary<string, string> { ["MIGraphXExecutionProvider"] = "/nonexistent/libmigraphx-ep.so" },
                epLibraryArgs: [],
                requiredProvider: ProviderId.MigraphX));
    }

    [Fact]
    public void GetShortName_ReturnsExpectedAliases()
    {
        Assert.Equal("cpu", ProviderArgs.GetShortName(ProviderId.Cpu));
        Assert.Equal("cuda", ProviderArgs.GetShortName(ProviderId.Cuda));
        Assert.Equal("tensorrt", ProviderArgs.GetShortName(ProviderId.Tensorrt));
        Assert.Equal("trt-rtx", ProviderArgs.GetShortName(ProviderId.TensorrtRtx));
        Assert.Equal("openvino", ProviderArgs.GetShortName(ProviderId.OpenVino));
        Assert.Equal("migraphx", ProviderArgs.GetShortName(ProviderId.MigraphX));
        Assert.Equal("qnn", ProviderArgs.GetShortName(ProviderId.Qnn));
        Assert.Equal("CustomEP", ProviderArgs.GetShortName(new ProviderId("CustomEP")));
    }

    [Fact]
    public void ResolveEpLibraries_BuiltInProvider_DoesNotAutoResolve()
    {
        var result = ProviderArgs.ResolveEpLibraries([], ProviderId.Cpu);
        Assert.Empty(result);

        result = ProviderArgs.ResolveEpLibraries([], ProviderId.Cuda);
        Assert.Empty(result);
    }

    [Fact]
    public void ResolveEpLibraries_ExplicitArg_OverridesAutoResolution()
    {
        var result = ProviderArgs.ResolveEpLibraries(
            ["NvTensorRTRTXExecutionProvider=/custom/override.so"],
            ProviderId.TensorrtRtx);

        Assert.Equal("/custom/override.so", result["NvTensorRTRTXExecutionProvider"]);
    }

    [Fact]
    public void ResolveEpLibraries_AutoResolvesFromCustomCatalogCache()
    {
        var tempRoot = Path.Combine(Path.GetTempPath(), "linml-test-" + Guid.NewGuid().ToString("N"));
        try
        {
            var fakeTrtDir = Path.Combine(tempRoot, KnownPlugins.TensorrtRtx.InstallSubdirectory);
            Directory.CreateDirectory(fakeTrtDir);
            var fakeSo = Path.Combine(fakeTrtDir, "libonnxruntime_providers_nv_tensorrt_rtx.so");
            File.WriteAllText(fakeSo, "fake-so-content");

            var result = ProviderArgs.ResolveEpLibraries([], ProviderId.TensorrtRtx, customRoot: tempRoot);

            Assert.True(result.ContainsKey("NvTensorRTRTXExecutionProvider"));
            Assert.Equal(fakeSo, result["NvTensorRTRTXExecutionProvider"]);
        }
        finally
        {
            if (Directory.Exists(tempRoot))
            {
                Directory.Delete(tempRoot, recursive: true);
            }
        }
    }

    [Fact]
    public void ResolveEpLibraries_TrtRtxCustomEp_OverridesVendoredWheel()
    {
        // TRT_RTX_CUSTOM_EP wins over the catalog cache so a locally built WSL2
        // fallback EP can be selected without uninstalling the wheel.
        var tempDir = Path.Combine(Path.GetTempPath(), "linml-test-" + Guid.NewGuid().ToString("N"));
        var envVar = ProviderArgs.TrtRtxCustomEpEnvVar;
        var original = Environment.GetEnvironmentVariable(envVar);
        try
        {
            var vendoredDir = Path.Combine(tempDir, KnownPlugins.TensorrtRtx.InstallSubdirectory);
            Directory.CreateDirectory(vendoredDir);
            File.WriteAllText(Path.Combine(vendoredDir, "libonnxruntime_providers_nv_tensorrt_rtx.so"), "wheel");

            var customSo = Path.Combine(tempDir, "custom", "libonnxruntime_providers_nv_tensorrt_rtx.so");
            Directory.CreateDirectory(Path.GetDirectoryName(customSo)!);
            File.WriteAllText(customSo, "custom");
            Environment.SetEnvironmentVariable(envVar, customSo);

            var result = ProviderArgs.ResolveEpLibraries([], ProviderId.TensorrtRtx, customRoot: tempDir);

            Assert.Equal(customSo, result["NvTensorRTRTXExecutionProvider"]);
        }
        finally
        {
            Environment.SetEnvironmentVariable(envVar, original);
            if (Directory.Exists(tempDir))
            {
                Directory.Delete(tempDir, recursive: true);
            }
        }
    }

    [Fact]
    public void ResolveEpLibraries_TrtRtxCustomEp_NonexistentPath_FallsBackToWheel()
    {
        var tempDir = Path.Combine(Path.GetTempPath(), "linml-test-" + Guid.NewGuid().ToString("N"));
        var envVar = ProviderArgs.TrtRtxCustomEpEnvVar;
        var original = Environment.GetEnvironmentVariable(envVar);
        try
        {
            var vendoredDir = Path.Combine(tempDir, KnownPlugins.TensorrtRtx.InstallSubdirectory);
            Directory.CreateDirectory(vendoredDir);
            var vendoredSo = Path.Combine(vendoredDir, "libonnxruntime_providers_nv_tensorrt_rtx.so");
            File.WriteAllText(vendoredSo, "wheel");

            Environment.SetEnvironmentVariable(envVar, Path.Combine(tempDir, "missing.so"));

            var result = ProviderArgs.ResolveEpLibraries([], ProviderId.TensorrtRtx, customRoot: tempDir);

            Assert.Equal(vendoredSo, result["NvTensorRTRTXExecutionProvider"]);
        }
        finally
        {
            Environment.SetEnvironmentVariable(envVar, original);
            if (Directory.Exists(tempDir))
            {
                Directory.Delete(tempDir, recursive: true);
            }
        }
    }

    [Fact]
    public void ResolveEpLibraries_TrtRtxCustomEp_DoesNotAffectOtherProviders()
    {
        var envVar = ProviderArgs.TrtRtxCustomEpEnvVar;
        var original = Environment.GetEnvironmentVariable(envVar);
        try
        {
            Environment.SetEnvironmentVariable(envVar, "/does/not/matter.so");

            Assert.Empty(ProviderArgs.ResolveEpLibraries([], ProviderId.Cuda));
        }
        finally
        {
            Environment.SetEnvironmentVariable(envVar, original);
        }
    }

    [Fact]
    public void ResolveEpLibraries_TrtRtxCustomEp_OverridesEnvMapping()
    {
        // env-gpu-deps.sh exports a TRT-RTX mapping; setting TRT_RTX_CUSTOM_EP
        // afterwards must still select the locally built plugin.
        var tempDir = Path.Combine(Path.GetTempPath(), "linml-test-" + Guid.NewGuid().ToString("N"));
        var libVar = ProviderArgs.EpLibrariesEnvVar;
        var customVar = ProviderArgs.TrtRtxCustomEpEnvVar;
        var originalLib = Environment.GetEnvironmentVariable(libVar);
        var originalCustom = Environment.GetEnvironmentVariable(customVar);
        try
        {
            Directory.CreateDirectory(tempDir);
            var customSo = Path.Combine(tempDir, "libonnxruntime_providers_nv_tensorrt_rtx.so");
            File.WriteAllText(customSo, "custom");

            Environment.SetEnvironmentVariable(customVar, customSo);
            Environment.SetEnvironmentVariable(
                libVar,
                "NvTensorRTRTXExecutionProvider=/env/stock/libonnxruntime_providers_nv_tensorrt_rtx.so");

            var result = ProviderArgs.ResolveEpLibraries([], ProviderId.TensorrtRtx);

            Assert.Equal(customSo, result["NvTensorRTRTXExecutionProvider"]);
            Assert.Single(result);
        }
        finally
        {
            Environment.SetEnvironmentVariable(libVar, originalLib);
            Environment.SetEnvironmentVariable(customVar, originalCustom);
            if (Directory.Exists(tempDir))
            {
                Directory.Delete(tempDir, recursive: true);
            }
        }
    }

    [Fact]
    public void ResolveEpLibraries_TrtRtxCustomEp_ExplicitArgStillWins()
    {
        // An explicit --ep-library must not be displaced by TRT_RTX_CUSTOM_EP.
        var tempDir = Path.Combine(Path.GetTempPath(), "linml-test-" + Guid.NewGuid().ToString("N"));
        var customVar = ProviderArgs.TrtRtxCustomEpEnvVar;
        var originalCustom = Environment.GetEnvironmentVariable(customVar);
        try
        {
            Directory.CreateDirectory(tempDir);
            var customSo = Path.Combine(tempDir, "libonnxruntime_providers_nv_tensorrt_rtx.so");
            File.WriteAllText(customSo, "custom");
            Environment.SetEnvironmentVariable(customVar, customSo);

            var result = ProviderArgs.ResolveEpLibraries(
                ["NvTensorRTRTXExecutionProvider=/cli/explicit.so"],
                ProviderId.TensorrtRtx);

            Assert.Equal("/cli/explicit.so", result["NvTensorRTRTXExecutionProvider"]);
        }
        finally
        {
            Environment.SetEnvironmentVariable(customVar, originalCustom);
            if (Directory.Exists(tempDir))
            {
                Directory.Delete(tempDir, recursive: true);
            }
        }
    }

    // ---- WSL2 build preference (fakes the WSL2 probe so it runs on any host) ----

    private sealed class WslLayout : IDisposable
    {
        private readonly string? _envBefore = Environment.GetEnvironmentVariable(ProviderArgs.EpLibrariesEnvVar);
        private readonly string? _customBefore = Environment.GetEnvironmentVariable("TRT_RTX_CUSTOM_EP");
        private readonly Func<bool> _probeBefore = LinML.Catalog.PluginExecutionProvider.WslProbe;

        public string Root { get; } = Path.Combine(Path.GetTempPath(), "linml-test-wsl-" + Guid.NewGuid().ToString("N"));
        public string Stock => Path.Combine(Root, KnownPlugins.TensorrtRtx.InstallSubdirectory, "libonnxruntime_providers_nv_tensorrt_rtx.so");
        public string Patched => Path.Combine(Root, "ep-plugins", "trt-rtx-wsl2", "linml_trt_rtx_ep", "libonnxruntime_providers_nv_tensorrt_rtx.so");

        public WslLayout(bool installStock = true, bool installPatched = true)
        {
            LinML.Catalog.PluginExecutionProvider.WslProbe = () => true;
            Environment.SetEnvironmentVariable("TRT_RTX_CUSTOM_EP", null);
            foreach (var (path, install) in new[] { (Stock, installStock), (Patched, installPatched) })
            {
                if (install)
                {
                    Directory.CreateDirectory(Path.GetDirectoryName(path)!);
                    File.WriteAllText(path, "not-a-real-elf");
                }
            }
        }

        public void SetEnv(string? value) => Environment.SetEnvironmentVariable(ProviderArgs.EpLibrariesEnvVar, value);

        public void Dispose()
        {
            LinML.Catalog.PluginExecutionProvider.WslProbe = _probeBefore;
            Environment.SetEnvironmentVariable(ProviderArgs.EpLibrariesEnvVar, _envBefore);
            Environment.SetEnvironmentVariable("TRT_RTX_CUSTOM_EP", _customBefore);
            Directory.Delete(Root, recursive: true);
        }
    }

    [Fact]
    public void ResolveEpLibraries_Wsl_InheritedStockMapping_IsReplacedByInstalledPatch()
    {
        using var layout = new WslLayout();
        layout.SetEnv($"NvTensorRTRTXExecutionProvider={layout.Stock}");

        var result = ProviderArgs.ResolveEpLibraries([], ProviderId.TensorrtRtx, layout.Root);

        // The patched WSL2 build is x86_64 only. An aarch64 host keeps the stock library it was given.
        string expected = KnownPlugins.TensorrtRtx.Architecture == "x64" ? layout.Patched : layout.Stock;
        Assert.Equal(expected, result["NvTensorRTRTXExecutionProvider"]);
        Assert.Single(result);
    }

    [Fact]
    public void ResolveEpLibraries_Wsl_ExplicitAndNonStockMappings_StayAuthoritative()
    {
        using var layout = new WslLayout();

        layout.SetEnv("NvTensorRTRTXExecutionProvider=/opt/my-own/libonnxruntime_providers_nv_tensorrt_rtx.so");
        var inherited = ProviderArgs.ResolveEpLibraries([], ProviderId.TensorrtRtx, layout.Root);
        Assert.Equal("/opt/my-own/libonnxruntime_providers_nv_tensorrt_rtx.so", inherited["NvTensorRTRTXExecutionProvider"]);

        layout.SetEnv($"NvTensorRTRTXExecutionProvider={layout.Stock}");
        var explicitArg = ProviderArgs.ResolveEpLibraries(
            [$"NvTensorRTRTXExecutionProvider={layout.Stock}"], ProviderId.TensorrtRtx, layout.Root);
        Assert.Equal(layout.Stock, explicitArg["NvTensorRTRTXExecutionProvider"]);
    }

    // The selection failure for a provider this host cannot run must not tell the user to install
    // it, whatever this process has registered: `run --require-provider migraphx` on a host without
    // ROCm printed the not-applicable hint and an install hint from the listing reason.
    [Fact]
    public void UnavailableReason_ProviderTheHostCannotRun_HasNoInstallHint()
    {
        // MIGraphX without ROCm reaches the generic not-loaded reason; a plugin for another
        // architecture (QNN on x64) is already worded as such and never had the hint.
        if (Commands.SetupCommand.ProbeAmdRocm())
        {
            return;
        }

        Assert.NotNull(ProviderArgs.NotApplicableNote(ProviderId.MigraphX));
        Assert.DoesNotContain("catalog install", InferencePipeline.UnavailableReason(ProviderId.MigraphX), StringComparison.Ordinal);
    }

    [Fact]
    public void RegisterCommandLineEpLibraries_FailsOnlyForCommandLineMappings()
    {
        using var layout = new WslLayout();
        layout.SetEnv("InheritedExecutionProvider=/nonexistent/inherited.so");

        ProviderArgs.RegisterCommandLineEpLibraries([]);

        Assert.Throws<ArgumentException>(() => ProviderArgs.RegisterCommandLineEpLibraries(
            ["CommandLineExecutionProvider=/nonexistent/explicit.so"]));
    }

    private static string VendorFakeLibrary(string root, PluginPackageSpec spec)
    {
        var dir = Path.Combine(root, spec.InstallSubdirectory);
        Directory.CreateDirectory(dir);
        var path = Path.Combine(dir, spec.LibraryFileName);
        File.WriteAllText(path, "fake-so-content");
        return path;
    }

    [Fact]
    public void ResolveSessionEpLibraries_NoPreferredProvider_ResolvesEveryVendoredApplicableSpec()
    {
        var tempRoot = Path.Combine(Path.GetTempPath(), "linml-test-" + Guid.NewGuid().ToString("N"));
        try
        {
            Directory.CreateDirectory(tempRoot);
            var applicable = KnownPlugins.All
                .Where(spec => ProviderArgs.NotApplicableNote(spec.Id) is null)
                .Select(spec => (Spec: spec, Path: VendorFakeLibrary(tempRoot, spec)))
                .ToList();
            Assert.NotEmpty(applicable);

            var result = ProviderArgs.ResolveSessionEpLibraries([], preferred: null, customRoot: tempRoot);

            Assert.All(applicable, entry => Assert.Equal(entry.Path, result[entry.Spec.RegistrationName]));
        }
        finally
        {
            Directory.Delete(tempRoot, recursive: true);
        }
    }

    [Fact]
    public void ResolveSessionEpLibraries_PreferredProvider_ResolvesOnlyThatSpec()
    {
        var tempRoot = Path.Combine(Path.GetTempPath(), "linml-test-" + Guid.NewGuid().ToString("N"));
        try
        {
            foreach (var spec in KnownPlugins.All)
            {
                VendorFakeLibrary(tempRoot, spec);
            }

            var result = ProviderArgs.ResolveSessionEpLibraries([], ProviderId.TensorrtRtx, customRoot: tempRoot);

            Assert.Equal(KnownPlugins.TensorrtRtx.RegistrationName, Assert.Single(result).Key);
        }
        finally
        {
            Directory.Delete(tempRoot, recursive: true);
        }
    }

    [Fact]
    public void ResolveSessionEpLibraries_TrtRtxCustomEp_ReplacesInheritedMapping()
    {
        using var layout = new WslLayout(installPatched: false);
        layout.SetEnv($"{KnownPlugins.TensorrtRtx.RegistrationName}={layout.Stock}");
        var custom = Path.Combine(layout.Root, "custom", KnownPlugins.TensorrtRtx.LibraryFileName);
        Directory.CreateDirectory(Path.GetDirectoryName(custom)!);
        File.WriteAllText(custom, "custom");
        Environment.SetEnvironmentVariable(ProviderArgs.TrtRtxCustomEpEnvVar, custom);

        var result = ProviderArgs.ResolveSessionEpLibraries([], ProviderId.TensorrtRtx, layout.Root);

        Assert.Equal(custom, Assert.Single(result).Value);
    }

    [Theory]
    [InlineData(null)]
    [InlineData("cpu")]
    public void ResolveSessionEpLibraries_MalformedEnvEntry_Throws(string? provider)
    {
        // The native entry point relies on this to reject a malformed LINML_EP_LIBRARIES.
        Environment.SetEnvironmentVariable(ProviderArgs.EpLibrariesEnvVar, "not-a-mapping");

        Assert.Throws<ArgumentException>(() =>
            ProviderArgs.ResolveSessionEpLibraries([], ProviderArgs.ParseProvider(provider)));
    }

    [Fact]
    public void ResolveAndRegisterSessionEpLibraries_InheritedFailure_IsSkippedWithWarning()
    {
        Environment.SetEnvironmentVariable(ProviderArgs.EpLibrariesEnvVar, "bogus-session=/nonexistent/libbogus.so");
        var warnings = new StringWriter();

        // CPU has no catalog plugin, so only the inherited mapping is registered.
        var registered = ProviderArgs.ResolveAndRegisterSessionEpLibraries([], ProviderId.Cpu, warnings);

        Assert.Empty(registered);
        Assert.Contains("skipping EP plugin library 'bogus-session'", warnings.ToString());
    }

    [Fact]
    public void ResolveAllVendoredEpLibraries_ResolvesEveryVendoredApplicableSpec()
    {
        var tempRoot = Path.Combine(Path.GetTempPath(), "linml-test-" + Guid.NewGuid().ToString("N"));
        try
        {
            Directory.CreateDirectory(tempRoot);
            // Which plugins apply depends on the host (OpenVINO is x64-only, QNN arm64-only).
            var applicable = KnownPlugins.All
                .Where(spec => ProviderArgs.NotApplicableNote(spec.Id) is null)
                .Select(spec => (Spec: spec, Path: VendorFakeLibrary(tempRoot, spec)))
                .ToList();
            Assert.NotEmpty(applicable);

            var result = ProviderArgs.ResolveAllVendoredEpLibraries([], customRoot: tempRoot);

            Assert.All(applicable, entry => Assert.Equal(entry.Path, result[entry.Spec.RegistrationName]));
        }
        finally
        {
            if (Directory.Exists(tempRoot))
            {
                Directory.Delete(tempRoot, recursive: true);
            }
        }
    }

    [Fact]
    public void ResolveAllVendoredEpLibraries_ExplicitMapping_StaysAuthoritative()
    {
        var tempRoot = Path.Combine(Path.GetTempPath(), "linml-test-" + Guid.NewGuid().ToString("N"));
        try
        {
            Directory.CreateDirectory(tempRoot);
            VendorFakeLibrary(tempRoot, KnownPlugins.TensorrtRtx);

            var result = ProviderArgs.ResolveAllVendoredEpLibraries(
                ["NvTensorRTRTXExecutionProvider=/custom/override.so"], customRoot: tempRoot);

            Assert.Equal("/custom/override.so", result["NvTensorRTRTXExecutionProvider"]);
        }
        finally
        {
            if (Directory.Exists(tempRoot))
            {
                Directory.Delete(tempRoot, recursive: true);
            }
        }
    }

    [Fact]
    public void ResolveAllVendoredEpLibraries_VendoredNonApplicableSpec_IsSkipped()
    {
        // QNN is arm64-only; even a vendored library must not resolve on an x64 host,
        // or every zero-config run pays a registration failure for a plugin that can
        // never apply. Only meaningful where the host really cannot run it.
        if (System.Runtime.InteropServices.RuntimeInformation.ProcessArchitecture
            != System.Runtime.InteropServices.Architecture.X64)
        {
            return;
        }

        var tempRoot = Path.Combine(Path.GetTempPath(), "linml-test-" + Guid.NewGuid().ToString("N"));
        try
        {
            Directory.CreateDirectory(tempRoot);
            VendorFakeLibrary(tempRoot, KnownPlugins.Qnn);

            var result = ProviderArgs.ResolveAllVendoredEpLibraries([], customRoot: tempRoot);

            Assert.DoesNotContain(result.Keys, key => key.Contains("QNN", StringComparison.OrdinalIgnoreCase));
        }
        finally
        {
            if (Directory.Exists(tempRoot))
            {
                Directory.Delete(tempRoot, recursive: true);
            }
        }
    }
}
