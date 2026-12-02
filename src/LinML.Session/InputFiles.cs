using LinML.Contracts;
using System.Globalization;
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
        if (!TryGetProperty(doc.RootElement, "tensors", out var tensors) || tensors.ValueKind != JsonValueKind.Array)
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

            string name = TryGetProperty(tensor, "name", out var n) && n.ValueKind == JsonValueKind.String ? n.GetString() ?? "" : "";
            bool integer = TryGetProperty(tensor, "type", out var t) && t.ValueKind == JsonValueKind.String && IsIntegerTypeName(t.GetString()!);
            if (integer && TryGetProperty(tensor, "data", out var data) && data.ValueKind == JsonValueKind.Array)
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

    /// <summary>
    /// Whether a JSON number is an integer with magnitude at most <see cref="LargestExactIntegerInput"/>,
    /// decided from its text. Going through a double first would turn 1.0000000000000001 into 1.0.
    /// </summary>
    private static bool IsExactIntegerInput(JsonElement value) =>
        value.ValueKind == JsonValueKind.Number && IsExactIntegerText(value.GetRawText());

    internal static bool IsExactIntegerText(string text)
    {
        int exponent = 0;
        string mantissa = text;
        int e = text.IndexOfAny(new[] { 'e', 'E' });
        if (e >= 0)
        {
            if (!int.TryParse(text.AsSpan(e + 1), NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out exponent))
            {
                return false;
            }

            mantissa = text[..e];
        }

        if (mantissa.StartsWith('-'))
        {
            mantissa = mantissa[1..];
        }

        int dot = mantissa.IndexOf('.');
        string digits = dot < 0 ? mantissa : mantissa[..dot] + mantissa[(dot + 1)..];
        long point = (dot < 0 ? mantissa.Length : dot) + (long)exponent; // digits before the decimal point

        string significant = digits.TrimStart('0');
        if (significant.Length == 0)
        {
            return true; // zero
        }

        long pointInSignificant = point - (digits.Length - significant.Length);
        if (pointInSignificant <= 0 || pointInSignificant > 8)
        {
            return false; // below one, or more integer digits than the limit can have
        }

        for (int i = (int)pointInSignificant; i < significant.Length; i++)
        {
            if (significant[i] != '0')
            {
                return false; // a fraction
            }
        }

        long magnitude = 0;
        for (int i = 0; i < pointInSignificant; i++)
        {
            magnitude = (magnitude * 10) + (i < significant.Length ? significant[i] - '0' : 0);
        }

        return magnitude <= LargestExactIntegerInput;
    }

    private static bool IsIntegerTypeName(string type) =>
        type.ToLowerInvariant() is "int64" or "long" or "int32" or "int";

    /// <summary>
    /// Finds a property by name without regard to case, as the deserializer does. Returns false
    /// for anything that is not an object.
    /// </summary>
    private static bool TryGetProperty(JsonElement obj, string name, out JsonElement value)
    {
        if (obj.ValueKind == JsonValueKind.Object)
        {
            foreach (var property in obj.EnumerateObject())
            {
                if (string.Equals(property.Name, name, StringComparison.OrdinalIgnoreCase))
                {
                    value = property.Value;
                    return true;
                }
            }
        }

        value = default;
        return false;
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
