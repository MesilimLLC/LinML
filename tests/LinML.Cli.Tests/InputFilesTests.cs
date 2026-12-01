using LinML.Cli;
using Xunit;

namespace LinML.Cli.Tests;

public class InputFilesTests
{
    [Theory]
    [InlineData("""{"tensors":null}""")]
    [InlineData("""{"tensors":[null]}""")]
    [InlineData("""{"tensors":[{"name":null}]}""")]
    [InlineData("""{"tensors":[{"type":null}]}""")]
    [InlineData("""{"tensors":[{"shape":null}]}""")]
    [InlineData("""{"tensors":[{"data":null}]}""")]
    public void ParseInputs_RejectsNulls(string json) =>
        Assert.Throws<ArgumentException>(() => InputFiles.ParseInputs(json));
}
