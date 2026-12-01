using System.Reflection;
using System.Runtime.InteropServices;
using Microsoft.ML.OnnxRuntime;

namespace LinML.Runtime.Onnx;

/// <summary>
/// Reads which execution provider the ORT graph partitioner assigned each node to, through
/// the C API's <c>Session_GetEpGraphAssignmentInfo</c> (ORT 1.24+). The managed wrapper does
/// not expose it, so this binds the function-table entries directly.
/// </summary>
/// <remarks>
/// A provider can accept a session yet claim none of the graph (its capability check rejects
/// every node), in which case ORT silently runs the whole model on the CPU EP. Session creation
/// succeeds and nothing else reports it; this is how LinML detects it without profiling.
/// Every failure here degrades to "unknown": the caller keeps today's behavior.
/// </remarks>
internal static class EpGraphAssignment
{
    /// <summary>Session config key that makes ORT record the assignment during session creation.</summary>
    public const string RecordConfigKey = "session.record_ep_graph_assignment_info";

    // OrtApi function-table slots, counted from onnxruntime_c_api.h. The table is append-only
    // across releases, so these indices hold for every runtime that serves API version 24+.
    // EpGraphAssignmentTests cross-checks them against the managed wrapper's own OrtApi mirror.
    internal const int SlotGetErrorMessage = 2;
    internal const int SlotReleaseStatus = 93;
    internal const int SlotCreateEnvWithOptions = 406;
    internal const int SlotSessionGetEpGraphAssignmentInfo = 407;
    internal const int SlotEpAssignedSubgraphGetEpName = 408;
    internal const int SlotEpAssignedSubgraphGetNodes = 409;

    /// <summary>First C API version that has the assignment functions.</summary>
    internal const uint MinApiVersion = 24;

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate IntPtr OrtGetApiBaseFn();

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate IntPtr GetApiFn(uint version);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate IntPtr GetAssignmentFn(IntPtr session, out IntPtr subgraphs, out UIntPtr count);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate IntPtr GetStringFn(IntPtr subgraph, out IntPtr utf8);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate IntPtr GetNodesFn(IntPtr subgraph, out IntPtr nodes, out UIntPtr count);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate IntPtr GetErrorMessageFn(IntPtr status);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate void ReleaseStatusFn(IntPtr status);

    private sealed record Api(
        GetAssignmentFn GetAssignment,
        GetStringFn GetEpName,
        GetNodesFn GetNodes,
        GetErrorMessageFn GetErrorMessage,
        ReleaseStatusFn ReleaseStatus);

    private static readonly Lazy<Api?> Bound = new(Bind);

    private static readonly FieldInfo? HandleField =
        typeof(InferenceSession).GetField("_nativeHandle", BindingFlags.Instance | BindingFlags.NonPublic);

    /// <summary>
    /// Node counts per execution provider, or null with a reason when the information is
    /// unavailable (runtime older than 1.24, recording not enabled, wrapper layout changed).
    /// </summary>
    public static IReadOnlyDictionary<string, int>? TryGetAssignedNodeCounts(InferenceSession session, out string? unavailableReason)
    {
        ArgumentNullException.ThrowIfNull(session);
        Api? api = Bound.Value;
        if (api is null)
        {
            unavailableReason = "ONNX Runtime does not serve C API version 24 (graph assignment info needs 1.24+)";
            return null;
        }

        if (HandleField?.GetValue(session) is not IntPtr handle || handle == IntPtr.Zero)
        {
            unavailableReason = "could not read the native session handle from the managed wrapper";
            return null;
        }

        try
        {
            IntPtr status = api.GetAssignment(handle, out IntPtr subgraphs, out UIntPtr count);
            if (status != IntPtr.Zero)
            {
                unavailableReason = ConsumeStatus(api, status);
                return null;
            }

            var counts = new Dictionary<string, int>(StringComparer.Ordinal);
            for (long i = 0; i < (long)count.ToUInt64(); i++)
            {
                IntPtr subgraph = Marshal.ReadIntPtr(subgraphs, checked((int)(i * IntPtr.Size)));
                string ep = ReadString(api, api.GetEpName, subgraph);
                Check(api, api.GetNodes(subgraph, out _, out UIntPtr nodeCount));
                counts[ep] = counts.GetValueOrDefault(ep) + checked((int)nodeCount.ToUInt64());
            }

            unavailableReason = null;
            return counts;
        }
        catch (Exception ex) when (ex is InvalidOperationException or OverflowException)
        {
            unavailableReason = ex.Message;
            return null;
        }
    }

    /// <summary>
    /// True when <paramref name="provider"/> (a non-CPU EP) was assigned no nodes while the CPU EP
    /// was assigned some: the provider is selected in name only. False when it holds nodes, when
    /// the graph is empty, or when the counts cover no CPU nodes either (nothing to conclude).
    /// </summary>
    public static bool ClaimedNoNodes(IReadOnlyDictionary<string, int> counts, string provider, out int cpuNodes)
    {
        cpuNodes = counts.GetValueOrDefault(LinML.Contracts.ProviderId.Cpu.Value);
        return provider != LinML.Contracts.ProviderId.Cpu.Value
            && counts.GetValueOrDefault(provider) == 0
            && cpuNodes > 0;
    }

    private static string ReadString(Api api, GetStringFn fn, IntPtr target)
    {
        Check(api, fn(target, out IntPtr utf8));
        return Marshal.PtrToStringUTF8(utf8) ?? string.Empty;
    }

    private static void Check(Api api, IntPtr status)
    {
        if (status != IntPtr.Zero)
        {
            throw new InvalidOperationException(ConsumeStatus(api, status));
        }
    }

    private static string ConsumeStatus(Api api, IntPtr status)
    {
        string message = Marshal.PtrToStringUTF8(api.GetErrorMessage(status)) ?? "unknown ORT error";
        api.ReleaseStatus(status);
        return message;
    }

    private static Api? Bind()
    {
        try
        {
            // Resolve the same native library the managed wrapper loaded (its DllImport resolver applies).
            IntPtr library = NativeLibrary.Load("onnxruntime", typeof(InferenceSession).Assembly, null);
            if (!NativeLibrary.TryGetExport(library, "OrtGetApiBase", out IntPtr getApiBaseExport))
            {
                return null;
            }

            IntPtr apiBase = Marshal.GetDelegateForFunctionPointer<OrtGetApiBaseFn>(getApiBaseExport)();
            if (apiBase == IntPtr.Zero)
            {
                return null;
            }

            // OrtApiBase is { GetApi, GetVersionString }; GetApi returns null for unsupported versions.
            IntPtr getApi = Marshal.ReadIntPtr(apiBase, 0);
            IntPtr table = Marshal.GetDelegateForFunctionPointer<GetApiFn>(getApi)(MinApiVersion);
            if (table == IntPtr.Zero)
            {
                return null;
            }

            T Slot<T>(int index) where T : Delegate =>
                Marshal.GetDelegateForFunctionPointer<T>(Marshal.ReadIntPtr(table, index * IntPtr.Size));

            return new Api(
                Slot<GetAssignmentFn>(SlotSessionGetEpGraphAssignmentInfo),
                Slot<GetStringFn>(SlotEpAssignedSubgraphGetEpName),
                Slot<GetNodesFn>(SlotEpAssignedSubgraphGetNodes),
                Slot<GetErrorMessageFn>(SlotGetErrorMessage),
                Slot<ReleaseStatusFn>(SlotReleaseStatus));
        }
        catch (Exception ex) when (ex is DllNotFoundException or BadImageFormatException or EntryPointNotFoundException)
        {
            return null;
        }
    }
}

/// <summary>
/// The provider registered and accepted the session, but its capability check claimed none
/// of the model's nodes, so the whole graph would run on the CPU EP under its name.
/// </summary>
public sealed class ProviderClaimedNoNodesException(string provider, int cpuNodes)
    : InvalidOperationException(
        $"Provider '{provider}' accepted the session but claimed none of the model's nodes; " +
        $"all {cpuNodes} would run on {LinML.Contracts.ProviderId.Cpu.Value}. " +
        "The provider does not support this model's operators.")
{
    public string Provider { get; } = provider;

    public int CpuNodes { get; } = cpuNodes;
}
