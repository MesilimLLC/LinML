using System.Globalization;
using System.Security.Cryptography;
using System.Text.Json;
using LinML.Contracts;
using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Xunit;

namespace LinML.Runtime.Onnx.Tests;

public class OutputTensorTests
{
    [Fact]
    public void Run_returns_int64_int32_and_float16_outputs_with_their_own_data_types()
    {
        string path = Path.Combine(AppContext.BaseDirectory, "fixtures", "typed-outputs.onnx");
        Assert.True(File.Exists(path), $"Fixture not copied to the test output: {path}");
        byte[] bytes = File.ReadAllBytes(path);
        var model = new ModelIdentity
        {
            Path = path,
            Sha256 = Convert.ToHexString(SHA256.HashData(bytes)).ToLowerInvariant(),
            SizeBytes = bytes.Length
        };
        var factory = new OnnxSessionFactory(NullLogger<OnnxSessionFactory>.Instance);
        using var session = factory.CreateSession(model, ProviderId.Cpu);

        var outputs = session.Run(
        [
            new TensorInput { Name = "x", DataType = TensorDataType.Float32, Shape = [3, 2], Data = [1, 2, 3, 4, 5, 6] }
        ]);

        Assert.Equal(
            [("as_int64", TensorDataType.Int64), ("as_int32", TensorDataType.Int32), ("as_float16", TensorDataType.Float16)],
            outputs.Select(o => (o.Name, o.DataType)));
        Assert.All(outputs, o => Assert.Equal([3, 2], o.Shape));
        Assert.All(outputs, o => Assert.Equal([1f, 2f, 3f, 4f, 5f, 6f], o.Data));
    }

    [Theory]
    [InlineData(16_777_217L)] // first integer float cannot hold
    [InlineData(-16_777_217L)]
    [InlineData(long.MaxValue)] // rounds to 2^63, which converts back to long.MaxValue
    public void Read_rejects_an_int64_value_float_cannot_hold_exactly(long value)
    {
        var output = NamedOnnxValue.CreateFromTensor("ids", new DenseTensor<long>(new[] { 0L, value }, new[] { 2 }));

        var ex = Assert.Throws<NotSupportedException>(() => OutputTensorReader.Read(output));

        Assert.Contains("'ids'", ex.Message);
        Assert.Contains(value.ToString(CultureInfo.InvariantCulture), ex.Message);
    }

    [Fact]
    public void Read_rejects_an_int32_value_float_cannot_hold_exactly()
    {
        var output = NamedOnnxValue.CreateFromTensor("ids", new DenseTensor<int>(new[] { int.MaxValue }, new[] { 1 }));

        var ex = Assert.Throws<NotSupportedException>(() => OutputTensorReader.Read(output));

        Assert.Contains("2147483647", ex.Message);
    }

    [Theory]
    [InlineData(16_777_218L)] // float holds it, but the limit is one range for every value
    [InlineData(134_217_728L)] // 2^27: float holds it, JSON writes 134217730
    [InlineData(-1_099_511_627_776L)] // -2^40: JSON writes -1.0995116E+12
    [InlineData(long.MinValue)]
    public void Read_rejects_a_large_integer_json_could_change(long value)
    {
        var output = NamedOnnxValue.CreateFromTensor("ids", new DenseTensor<long>(new[] { value }, new[] { 1 }));

        var ex = Assert.Throws<NotSupportedException>(() => OutputTensorReader.Read(output));

        Assert.Contains("'ids'", ex.Message);
        Assert.Contains(value.ToString(CultureInfo.InvariantCulture), ex.Message);
    }

    [Fact]
    public void Read_returns_integers_up_to_the_limit_unchanged_through_json()
    {
        long[] values = [-16_777_216, -16_777_215, 0, 10_000_000, 16_777_215, 16_777_216];
        var output = NamedOnnxValue.CreateFromTensor("ids", new DenseTensor<long>(values, new[] { values.Length }));

        string json = JsonSerializer.Serialize(OutputTensorReader.Read(output).Data);

        // The Python, Go and Rust bindings read JSON numbers as doubles.
        Assert.Equal(values.Select(v => (double)v), JsonSerializer.Deserialize<double[]>(json)!);
    }

    [Fact]
    public void Read_names_the_output_and_type_it_cannot_return()
    {
        var output = NamedOnnxValue.CreateFromTensor("scores", new DenseTensor<double>(new[] { 1d }, new[] { 1 }));

        var ex = Assert.Throws<NotSupportedException>(() => OutputTensorReader.Read(output));

        Assert.Contains("'scores'", ex.Message);
        Assert.Contains("double", ex.Message);
    }

    [Fact]
    public void Read_rejects_a_non_tensor_output_by_name()
    {
        var element = NamedOnnxValue.CreateFromTensor("item", new DenseTensor<float>(new[] { 1f }, new[] { 1 }));
        var output = NamedOnnxValue.CreateFromSequence("probabilities", new List<NamedOnnxValue> { element });

        var ex = Assert.Throws<NotSupportedException>(() => OutputTensorReader.Read(output));

        Assert.Contains("'probabilities'", ex.Message);
        Assert.Contains("not a tensor", ex.Message);
    }
}
