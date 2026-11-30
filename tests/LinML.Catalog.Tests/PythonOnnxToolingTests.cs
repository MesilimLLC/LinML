using Xunit;

namespace LinML.Catalog.Tests;

public class PythonOnnxToolingTests
{
    [Theory]
    [InlineData(2, "ERROR: no such option: --python", true)]
    [InlineData(2, "unrecognized arguments: --python", true)]
    [InlineData(1, "Could not fetch package metadata", false)]
    [InlineData(0, "", false)]
    public void ShouldFallbackToPythonModule_OnlyForUnsupportedPythonOption(
        int exitCode, string output, bool expected)
    {
        Assert.Equal(expected, PythonOnnxTooling.ShouldFallbackToPythonModule(new PipResult(exitCode, output)));
    }
}
