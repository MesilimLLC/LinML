using LinML.Contracts;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace LinML.Cli;

/// <summary>
/// Shared input-file handling for CLI commands: parsing --inputs JSON and
/// identifying --model files. Schemas are documented in docs/input-schema.md.
/// </summary>
internal static class InputFiles
{
    public static readonly JsonSerializerOptions JsonOptions = new()
    {
        WriteIndented = true,
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        PropertyNameCaseInsensitive = true,
        Converters =
        {
            new ProviderIdJsonConverter(),
            new JsonStringEnumConverter()
        }
    };

    /// <summary>Single-line JSON options for the `serve` request/response stream.</summary>
    public static readonly JsonSerializerOptions JsonLineOptions = new(JsonOptions)
    {
        WriteIndented = false
    };

    /// <summary>Read and parse an --inputs JSON file into tensor inputs.</summary>
    public static async Task<List<TensorInput>> ReadInputsAsync(string path)
    {
        var inputsJson = await File.ReadAllTextAsync(path);
        return ParseInputs(inputsJson);
    }

    /// <summary>
    /// Largest magnitude at which every integer is exact in float32 and in its JSON text. Inputs
    /// are carried as float32, so an integer tensor beyond it would be silently rounded.
    /// </summary>
    internal const long LargestExactIntegerInput = 1L << 24;

    /// <summary>Parse an inputs JSON document (file content or `serve` request line).</summary>
    public static List<TensorInput> ParseInputs(string inputsJson)
    {
        var inputDoc = JsonSerializer.Deserialize(inputsJson, LinMLJsonContext.Default.InputDocument)
            ?? throw new InvalidOperationException("Failed to parse inputs JSON");

        RejectInexactIntegers(inputsJson);
        return ToTensorInputs(inputDoc);
    }

    /// <summary>
    /// Fails when an int64 or int32 input holds a value that float32 cannot carry exactly. The
    /// check reads the raw JSON, because the float32 data that the document keeps has already
    /// rounded such a value.
    /// </summary>
    internal static void RejectInexactIntegers(string inputsJson)
    {
        using var doc = JsonDocument.Parse(inputsJson);
        if (!doc.RootElement.TryGetProperty("tensors", out var tensors) || tensors.ValueKind != JsonValueKind.Array)
        {
            return;
        }

        int index = 0;
        foreach (var tensor in tensors.EnumerateArray())
        {
            // Malformed entries are reported by ToTensorInputs, with its own messages.
            if (tensor.ValueKind != JsonValueKind.Object)
            {
                index++;
                continue;
            }

            string name = tensor.TryGetProperty("name", out var n) && n.ValueKind == JsonValueKind.String ? n.GetString() ?? "" : "";
            string type = tensor.TryGetProperty("type", out var t) && t.ValueKind == JsonValueKind.String ? t.GetString() ?? "" : "";
            bool integer = type.Length > 0 && ParseDataType(type) is TensorDataType.Int64 or TensorDataType.Int32;
            if (integer && tensor.TryGetProperty("data", out var data) && data.ValueKind == JsonValueKind.Array)
            {
                foreach (var value in data.EnumerateArray())
                {
                    if (!IsExactIntegerInput(value))
                    {
                        throw new ArgumentException(
                            $"tensors[{index}] '{name}' holds {value.GetRawText()}. Integer inputs are passed to the model as float32, " +
                            $"which carries integers exactly only from {-LargestExactIntegerInput} to {LargestExactIntegerInput}.");
                    }
                }
            }

            index++;
        }
    }

    private static bool IsExactIntegerInput(JsonElement value)
    {
        if (!value.TryGetDouble(out double d))
        {
            return false;
        }

        return d == Math.Floor(d) && Math.Abs(d) <= LargestExactIntegerInput;
    }

    /// <summary>Map a parsed inputs document to tensor inputs. Shared by the CLI and the native library.</summary>
    public static List<TensorInput> ToTensorInputs(InputDocument inputDoc) =>
        (inputDoc.Tensors ?? throw new ArgumentException("'tensors' must not be null"))
            .Select(ToTensorInput)
            .ToList();

    private static TensorInput ToTensorInput(TensorSpec? spec, int index)
    {
        // JSON can set any of these to null despite the non-nullable annotations.
        if (spec is not { Name: not null, Type: not null, Shape: not null, Data: not null })
        {
            throw new ArgumentException($"tensors[{index}] and its name, type, shape and data must not be null");
        }

        return new TensorInput
        {
            Name = spec.Name,
            DataType = ParseDataType(spec.Type),
            Shape = spec.Shape,
            Data = spec.Data
        };
    }

    /// <summary>Synchronous <see cref="IdentifyModelAsync"/>.</summary>
    public static ModelIdentity IdentifyModel(string path)
    {
        using var stream = File.OpenRead(path);
        return new ModelIdentity
        {
            Path = Path.GetFullPath(path),
            Sha256 = Convert.ToHexString(SHA256.HashData(stream)).ToLowerInvariant(),
            SizeBytes = stream.Length
        };
    }

    /// <summary>Compute the identity (path, sha256, size) of a model file.</summary>
    public static async Task<ModelIdentity> IdentifyModelAsync(string path)
    {
        await using var stream = File.OpenRead(path);
        var hash = await SHA256.HashDataAsync(stream);
        return new ModelIdentity
        {
            Path = Path.GetFullPath(path),
            Sha256 = Convert.ToHexString(hash).ToLowerInvariant(),
            SizeBytes = stream.Length
        };
    }

    public static TensorDataType ParseDataType(string type) => type.ToLowerInvariant() switch
    {
        "float32" or "float" => TensorDataType.Float32,
        "float16" => TensorDataType.Float16,
        "int64" or "long" => TensorDataType.Int64,
        "int32" or "int" => TensorDataType.Int32,
        _ => throw new ArgumentException($"Unknown tensor type: {type}")
    };

    public sealed record InputDocument
    {
        public List<TensorSpec> Tensors { get; init; } = [];
    }

    public sealed record TensorSpec
    {
        public string Name { get; init; } = "";
        public string Type { get; init; } = "float32";
        public List<int> Shape { get; init; } = [];
        public List<float> Data { get; init; } = [];
    }
}
