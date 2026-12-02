using LinML.Cli;
using LinML.Contracts;
using Xunit;

namespace LinML.Cli.Tests;

/// <summary>
/// Inputs are carried as float32, so an integer tensor is accepted only where every integer is
/// exact in float32 and in the JSON text. Anything else must fail, not round.
/// </summary>
public class InexactIntegerInputTests
{
    private static string Input(string type, string data) =>
        $$"""{"tensors":[{"name":"ids","type":"{{type}}","shape":[1],"data":[{{data}}]}]}""";

    [Theory]
    [InlineData("int64", "16777217")]
    [InlineData("int64", "-16777217")]
    [InlineData("int64", "134217728")]
    [InlineData("int32", "2147483647")]
    [InlineData("int64", "1.5")]
    [InlineData("int64", "1.0000000000000001")] // parses to exactly 1.0 as a double
    [InlineData("int64", "16777216.000000001")] // rounds to the upper boundary as a double
    [InlineData("int64", "1.5e0")]
    [InlineData("int64", "16777217e0")]
    [InlineData("int64", "123456789012345678901234567890")]
    public void Rejects_integer_inputs_float32_cannot_carry(string type, string value)
    {
        var ex = Assert.Throws<ArgumentException>(() => InputFiles.ParseInputs(Input(type, value)));

        Assert.Contains("'ids'", ex.Message);
        Assert.Contains(value, ex.Message);
    }

    [Theory]
    [InlineData("int64", "16777216")]
    [InlineData("int64", "-16777216")]
    [InlineData("int64", "30522")]
    [InlineData("int64", "1.0")]
    [InlineData("int64", "1e3")]
    [InlineData("int64", "2.5e1")]
    [InlineData("int64", "-0")]
    [InlineData("int64", "0.0")]
    [InlineData("int32", "0")]
    public void Accepts_integers_in_the_exact_range(string type, string value)
    {
        var inputs = InputFiles.ParseInputs(Input(type, value));

        Assert.Single(inputs);
    }

    [Fact]
    public void Rejects_a_value_too_large_to_parse_as_a_number()
    {
        // Whatever the parser does with a number this large, the input must not be accepted.
        Assert.ThrowsAny<Exception>(() => InputFiles.ParseInputs(Input("int64", "1e400")));
    }

    [Fact]
    public void Property_names_are_matched_without_regard_to_case_as_deserialization_does()
    {
        string json = """{"Tensors":[{"Name":"ids","Type":"int64","Shape":[1],"Data":[16777217]}]}""";

        var ex = Assert.Throws<ArgumentException>(() => InputFiles.ParseInputs(json));

        Assert.Contains("'ids'", ex.Message);
    }

    [Fact]
    public void Unknown_tensor_type_keeps_its_own_error()
    {
        var ex = Assert.Throws<ArgumentException>(() => InputFiles.ParseInputs(Input("bfloat16", "1")));

        Assert.Equal("Unknown tensor type: bfloat16", ex.Message);
    }

    [Fact]
    public void Float32_inputs_are_not_range_checked()
    {
        var inputs = InputFiles.ParseInputs(Input("float32", "16777217"));

        Assert.Equal(TensorDataType.Float32, inputs[0].DataType);
    }
}
