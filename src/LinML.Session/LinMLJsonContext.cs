using System.Text.Json.Serialization;
using LinML.Contracts;

namespace LinML.Cli;

/// <summary>
/// Source-generated JSON metadata for the wire types shared between the CLI and the
/// native library. AOT-safe: no reflection over contracts at runtime. Serialization
/// matches the CLI's reflection-based options (camelCase, case-insensitive reads,
/// indented writes), including ProviderId and TensorDataType rendering
/// (see the [JsonConverter] attributes on those types).
/// </summary>
[JsonSourceGenerationOptions(
    PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase,
    PropertyNameCaseInsensitive = true,
    WriteIndented = true)]
[JsonSerializable(typeof(InputFiles.InputDocument))]
[JsonSerializable(typeof(InferenceResult))]
[JsonSerializable(typeof(Dictionary<string, string>))]
internal partial class LinMLJsonContext : JsonSerializerContext
{
}
