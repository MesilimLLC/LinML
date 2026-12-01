using LinML.Contracts;
using System.Text;

namespace LinML.Runtime.Onnx;

/// <summary>
/// Lightweight, zero-dependency streaming Protocol Buffers reader for ONNX ModelProto.
/// Safely skips large tensor initializers and weights to extract graph topology and metadata in milliseconds.
/// </summary>
internal static class OnnxProtobufReader
{
    public sealed record ParsedProto
    {
        public long IrVersion { get; init; }
        public List<(string Domain, long Version)> OpsetImports { get; init; } = [];
        public string? ProducerName { get; init; }
        public string? ProducerVersion { get; init; }
        public string? Domain { get; init; }
        public long ModelVersion { get; init; }
        public string? DocString { get; init; }
        public Dictionary<string, string> MetadataProps { get; init; } = [];
        public int NodeCount { get; init; }
        public List<string> Operators { get; init; } = [];
    }

    /// <summary>
    /// How many levels of control-flow subgraph (an <c>If</c>/<c>Loop</c>/<c>Scan</c> body held
    /// in a node attribute) are searched when subgraphs are included. Real models nest a few
    /// levels at most; the cap only bounds recursion on malformed input.
    /// </summary>
    internal const int MaxSubgraphDepth = 32;

    /// <summary>
    /// Parses the model header and main graph. With <paramref name="includeSubgraphs"/>,
    /// <see cref="ParsedProto.Operators"/> also lists the operators of nodes inside
    /// control-flow subgraphs; <see cref="ParsedProto.NodeCount"/> still counts main-graph
    /// nodes only. Off by default so model inspection reports the main graph, as before.
    /// </summary>
    public static ParsedProto Parse(Stream stream, bool includeSubgraphs = false)
    {
        int subgraphBudget = includeSubgraphs ? MaxSubgraphDepth : 0;
        long irVersion = 0;
        var opsets = new List<(string Domain, long Version)>();
        string? producerName = null;
        string? producerVersion = null;
        string? domain = null;
        long modelVersion = 0;
        string? docString = null;
        var metadata = new Dictionary<string, string>();
        var ops = new HashSet<string>(StringComparer.Ordinal);
        int nodeCount = 0;

        while (stream.Position < stream.Length)
        {
            if (!TryReadTag(stream, out int fieldNumber, out int wireType)) break;

            if (wireType == 0) // Varint
            {
                var val = ReadVarint(stream);
                if (fieldNumber == 1) irVersion = (long)val;
                else if (fieldNumber == 5) modelVersion = (long)val;
            }
            else if (wireType == 2) // Length-delimited
            {
                long len = (long)ReadVarint(stream);
                if (len < 0 || len > stream.Length - stream.Position)
                {
                    throw new InvalidDataException($"Invalid length-delimited field length: {len}");
                }
                long end = stream.Position + len;

                if (fieldNumber == 2) // producer_name
                {
                    producerName = ReadString(stream, (int)len);
                }
                else if (fieldNumber == 3) // producer_version
                {
                    producerVersion = ReadString(stream, (int)len);
                }
                else if (fieldNumber == 4) // domain
                {
                    domain = ReadString(stream, (int)len);
                }
                else if (fieldNumber == 6) // doc_string
                {
                    docString = ReadString(stream, (int)len);
                }
                else if (fieldNumber == 8) // opset_import
                {
                    var op = ParseOpset(stream, end);
                    opsets.Add(op);
                }
                else if (fieldNumber == 14) // metadata_props
                {
                    var (k, v) = ParseStringEntry(stream, end);
                    if (k != null) metadata[k] = v ?? "";
                }
                else if (fieldNumber == 7) // graph
                {
                    nodeCount += ParseGraph(stream, end, ops, subgraphBudget);
                }
                else
                {
                    stream.Seek(len, SeekOrigin.Current);
                }

                if (stream.Position != end)
                {
                    stream.Position = Math.Min(end, stream.Length);
                }
            }
            else if (wireType == 1) stream.Seek(8, SeekOrigin.Current);
            else if (wireType == 5) stream.Seek(4, SeekOrigin.Current);
            else break;
        }

        var sortedOps = ops.OrderBy(o => o, StringComparer.Ordinal).ToList();
        return new ParsedProto
        {
            IrVersion = irVersion,
            OpsetImports = opsets,
            ProducerName = producerName,
            ProducerVersion = producerVersion,
            Domain = domain,
            ModelVersion = modelVersion,
            DocString = docString,
            MetadataProps = metadata,
            NodeCount = nodeCount,
            Operators = sortedOps
        };
    }

    private static (string Domain, long Version) ParseOpset(Stream stream, long end)
    {
        string domain = "";
        long version = 0;
        while (stream.Position < end)
        {
            if (!TryReadTag(stream, out int fieldNumber, out int wireType)) break;
            if (wireType == 0)
            {
                long val = (long)ReadVarint(stream);
                if (fieldNumber == 2) version = val;
            }
            else if (wireType == 2)
            {
                long len = (long)ReadVarint(stream);
                if (len < 0 || len > stream.Length - stream.Position)
                {
                    throw new InvalidDataException($"Invalid length-delimited field length: {len}");
                }
                if (fieldNumber == 1) domain = ReadString(stream, (int)len);
                else stream.Seek(len, SeekOrigin.Current);
            }
            else SkipField(stream, wireType);
        }
        return (domain, version);
    }

    private static (string? Key, string? Value) ParseStringEntry(Stream stream, long end)
    {
        string? key = null;
        string? val = null;
        while (stream.Position < end)
        {
            if (!TryReadTag(stream, out int fieldNumber, out int wireType)) break;
            if (wireType == 2)
            {
                long len = (long)ReadVarint(stream);
                if (len < 0 || len > stream.Length - stream.Position)
                {
                    throw new InvalidDataException($"Invalid length-delimited field length: {len}");
                }
                if (fieldNumber == 1) key = ReadString(stream, (int)len);
                else if (fieldNumber == 2) val = ReadString(stream, (int)len);
                else stream.Seek(len, SeekOrigin.Current);
            }
            else SkipField(stream, wireType);
        }
        return (key, val);
    }

    // subgraphBudget: further levels of subgraph nesting that may be entered; 0 skips subgraphs.
    private static int ParseGraph(Stream stream, long end, HashSet<string> ops, int subgraphBudget)
    {
        int count = 0;
        while (stream.Position < end)
        {
            if (!TryReadTag(stream, out int fieldNumber, out int wireType)) break;
            if (wireType == 2)
            {
                long len = (long)ReadVarint(stream);
                if (len < 0 || len > stream.Length - stream.Position)
                {
                    throw new InvalidDataException($"Invalid length-delimited field length: {len}");
                }
                long nodeEnd = stream.Position + len;
                if (fieldNumber == 1) // node (NodeProto)
                {
                    count++;
                    ParseNode(stream, nodeEnd, ops, subgraphBudget);
                }
                else
                {
                    stream.Seek(len, SeekOrigin.Current);
                }

                if (stream.Position != nodeEnd)
                {
                    stream.Position = Math.Min(nodeEnd, stream.Length);
                }
            }
            else SkipField(stream, wireType);
        }
        return count;
    }

    private static void ParseNode(Stream stream, long end, HashSet<string> ops, int subgraphBudget)
    {
        while (stream.Position < end)
        {
            if (!TryReadTag(stream, out int fieldNumber, out int wireType)) break;
            if (wireType == 2)
            {
                long len = (long)ReadVarint(stream);
                if (len < 0 || len > stream.Length - stream.Position)
                {
                    throw new InvalidDataException($"Invalid length-delimited field length: {len}");
                }
                long fieldEnd = stream.Position + len;
                if (fieldNumber == 4) // op_type
                {
                    string op = ReadString(stream, (int)len);
                    if (!string.IsNullOrEmpty(op)) ops.Add(op);
                }
                else if (fieldNumber == 5 && subgraphBudget > 0) // attribute (AttributeProto)
                {
                    ParseAttribute(stream, fieldEnd, ops, subgraphBudget - 1);
                    if (stream.Position != fieldEnd)
                    {
                        stream.Position = Math.Min(fieldEnd, stream.Length);
                    }
                }
                else
                {
                    stream.Seek(len, SeekOrigin.Current);
                }
            }
            else SkipField(stream, wireType);
        }
    }

    // AttributeProto holds a control-flow body in `g` (6) or `graphs` (11), both GraphProto.
    private static void ParseAttribute(Stream stream, long end, HashSet<string> ops, int subgraphBudget)
    {
        while (stream.Position < end)
        {
            if (!TryReadTag(stream, out int fieldNumber, out int wireType)) break;
            if (wireType == 2)
            {
                long len = (long)ReadVarint(stream);
                if (len < 0 || len > stream.Length - stream.Position)
                {
                    throw new InvalidDataException($"Invalid length-delimited field length: {len}");
                }
                long fieldEnd = stream.Position + len;
                if (fieldNumber is 6 or 11)
                {
                    ParseGraph(stream, fieldEnd, ops, subgraphBudget);
                    if (stream.Position != fieldEnd)
                    {
                        stream.Position = Math.Min(fieldEnd, stream.Length);
                    }
                }
                else
                {
                    stream.Seek(len, SeekOrigin.Current);
                }
            }
            else SkipField(stream, wireType);
        }
    }

    private static bool TryReadTag(Stream stream, out int fieldNumber, out int wireType)
    {
        fieldNumber = 0;
        wireType = 0;
        if (stream.Position >= stream.Length) return false;
        ulong tag = ReadVarint(stream);
        fieldNumber = (int)(tag >> 3);
        wireType = (int)(tag & 7);
        return fieldNumber > 0;
    }

    private static ulong ReadVarint(Stream stream)
    {
        ulong result = 0;
        int shift = 0;
        int iterations = 0;
        const int maxVarintBytes = 10;

        while (true)
        {
            if (++iterations > maxVarintBytes)
            {
                throw new InvalidDataException("Varint exceeds maximum length of 10 bytes");
            }

            int b = stream.ReadByte();
            if (b < 0) break;
            result |= (ulong)(b & 0x7F) << shift;
            if ((b & 0x80) == 0) break;
            shift += 7;
        }
        return result;
    }

    private static string ReadString(Stream stream, int length)
    {
        byte[] bytes = new byte[length];
        int read = 0;
        while (read < length)
        {
            int r = stream.Read(bytes, read, length - read);
            if (r <= 0) break;
            read += r;
        }
        return Encoding.UTF8.GetString(bytes, 0, read);
    }

    private static void SkipField(Stream stream, int wireType)
    {
        if (wireType == 0) ReadVarint(stream);
        else if (wireType == 1) stream.Seek(8, SeekOrigin.Current);
        else if (wireType == 2)
        {
            long len = (long)ReadVarint(stream);
            if (len < 0 || len > stream.Length - stream.Position)
            {
                throw new InvalidDataException($"Invalid length-delimited field length: {len}");
            }
            stream.Seek(len, SeekOrigin.Current);
        }
        else if (wireType == 5) stream.Seek(4, SeekOrigin.Current);
    }

    /// <summary>
    /// Extract input or output tensor metadata from the parsed protobuf graph structure.
    /// Used as a fallback when InferenceSession cannot be opened.
    /// </summary>
    public static List<ModelTensorMetadata> ExtractGraphTensors(ParsedProto proto, bool isInput)
    {
        var tensors = new List<ModelTensorMetadata>();
        // This is a simplified fallback — in a full implementation, we would parse
        // the graph's value_info and inputs/outputs fields more thoroughly.
        // For now, return empty list to indicate the fallback was attempted.
        return tensors;
    }
}
