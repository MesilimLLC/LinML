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

    /// <summary>Parse an inputs JSON document (file content or `serve` request line).</summary>
    public static List<TensorInput> ParseInputs(string inputsJson)
    {
        var inputDoc = JsonSerializer.Deserialize(inputsJson, LinMLJsonContext.Default.InputDocument)
            ?? throw new InvalidOperationException("Failed to parse inputs JSON");

        return ToTensorInputs(inputDoc);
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
