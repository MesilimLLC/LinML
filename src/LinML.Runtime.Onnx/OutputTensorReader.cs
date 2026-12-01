using LinML.Contracts;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace LinML.Runtime.Onnx;

/// <summary>
/// Copies one ONNX Runtime output into a <see cref="TensorOutput"/>. Output data is carried as
/// float32 whatever the tensor's element type, so a value that would change on the way is an
/// error rather than a silently different number.
/// </summary>
internal static class OutputTensorReader
{
    /// <summary>
    /// 2^63, one past <see cref="long.MaxValue"/>, and what that value becomes as a float. On
    /// .NET 9 and later, casting it to long saturates at <see cref="long.MaxValue"/>, so a
    /// round-trip comparison alone would accept a value the float does not hold.
    /// </summary>
    private const float TwoToThe63 = 9_223_372_036_854_775_808f;

    public static TensorOutput Read(NamedOnnxValue output) => output.Value switch
    {
        Tensor<float> t => Create(output.Name, TensorDataType.Float32, t, t.ToArray()),
        Tensor<Float16> t => Create(output.Name, TensorDataType.Float16, t, [.. t.Select(v => v.ToFloat())]),
        Tensor<long> t => Create(output.Name, TensorDataType.Int64, t, [.. t.Select(v => Exact(v, output.Name))]),
        Tensor<int> t => Create(output.Name, TensorDataType.Int32, t, [.. t.Select(v => Exact(v, output.Name))]),
        var value => throw new NotSupportedException(
            $"Output '{output.Name}' is {Describe(value)}. LinML returns float32, float16, int64 and int32 tensor outputs.")
    };

    private static float Exact(long value, string name)
    {
        float result = value;
        if (result >= TwoToThe63 || (long)result != value)
        {
            throw new NotSupportedException(
                $"Output '{name}' holds {value}, which float32 cannot represent exactly. LinML returns output data as float32.");
        }

        return result;
    }

    private static string Describe(object? value) => value switch
    {
        Tensor<double> => "a double tensor",
        Tensor<BFloat16> => "a bfloat16 tensor",
        Tensor<bool> => "a bool tensor",
        Tensor<string> => "a string tensor",
        Tensor<sbyte> => "an int8 tensor",
        Tensor<byte> => "a uint8 tensor",
        Tensor<short> => "an int16 tensor",
        Tensor<ushort> => "a uint16 tensor",
        Tensor<uint> => "a uint32 tensor",
        Tensor<ulong> => "a uint64 tensor",
        TensorBase => "a tensor of an unrecognized element type",
        _ => "not a tensor (a sequence or map)"
    };

    private static TensorOutput Create<T>(string name, TensorDataType dataType, Tensor<T> tensor, float[] data) => new()
    {
        Name = name,
        DataType = dataType,
        Shape = tensor.Dimensions.ToArray(),
        Data = data
    };
}
