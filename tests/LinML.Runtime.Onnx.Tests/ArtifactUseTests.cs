using System.Security.Cryptography;
using LinML.Catalog;
using LinML.Contracts;
using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.ML.OnnxRuntime.Tensors;
using Xunit;

namespace LinML.Runtime.Onnx.Tests;

/// <summary>
/// What <see cref="IInferenceSession.ArtifactUse"/> reports for a CPU session. CPU has no
/// compile step that writes an artifact, so the artifact is planted at the path the factory
/// looks in. Loading a compiled artifact that really works needs a compiling EP and is covered
/// by the RTX host check, not here.
/// </summary>
[Collection(XdgCacheHomeCollection.Name)]
public sealed class ArtifactUseTests : IDisposable
{
    private readonly string _root = Directory.CreateTempSubdirectory("linml-artifact-use-").FullName;
    private readonly string? _xdgBefore = Environment.GetEnvironmentVariable("XDG_CACHE_HOME");
    private readonly ModelIdentity _model;

    public ArtifactUseTests()
    {
        Environment.SetEnvironmentVariable("XDG_CACHE_HOME", _root);
        string path = Path.Combine(AppContext.BaseDirectory, "fixtures", "model.onnx");
        byte[] bytes = File.ReadAllBytes(path);
        _model = new ModelIdentity
        {
            Path = path,
            Sha256 = Convert.ToHexString(SHA256.HashData(bytes)).ToLowerInvariant(),
            SizeBytes = bytes.Length
        };
    }

    public void Dispose()
    {
        Environment.SetEnvironmentVariable("XDG_CACHE_HOME", _xdgBefore);
        try { Directory.Delete(_root, recursive: true); } catch (IOException) { }
    }

    private string ArtifactPath() => EpContextCache.CompiledModelPath(
        Path.Combine(_root, "linml"),
        ProviderId.Cpu.Value,
        OnnxRuntimeDiagnostics.GetRuntimeVersion(),
        EpContextCache.ModelDigest(_model.Path),
        options: null);

    private static IInferenceSession CreateSession(ModelIdentity model) =>
        new OnnxSessionFactory(NullLogger<OnnxSessionFactory>.Instance).CreateSession(model, ProviderId.Cpu);

    [Fact]
    public void Reports_none_when_no_artifact_is_cached()
    {
        using var session = CreateSession(_model);

        Assert.Equal(ArtifactUseStates.None, session.ArtifactUse);
    }

    [Fact]
    public void Reports_rejected_when_a_cached_artifact_fails_to_load_and_the_model_still_runs()
    {
        string artifact = ArtifactPath();
        Directory.CreateDirectory(Path.GetDirectoryName(artifact)!);
        File.WriteAllBytes(artifact, OnnxCompilerTests.CreateModel("EPContext"));

        using var session = CreateSession(_model);

        Assert.Equal(ArtifactUseStates.Rejected, session.ArtifactUse);
        var outputs = session.Run(
        [
            new TensorInput { Name = "x", DataType = TensorDataType.Float32, Shape = [3, 2], Data = [1, 2, 3, 4, 5, 6] }
        ]);
        Assert.Single(outputs);
    }
}

[CollectionDefinition(Name, DisableParallelization = true)]
public static class XdgCacheHomeCollection
{
    public const string Name = "XdgCacheHome";
}
