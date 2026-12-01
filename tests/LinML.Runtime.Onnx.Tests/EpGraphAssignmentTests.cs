using System.Reflection;
using LinML.Contracts;
using Microsoft.ML.OnnxRuntime;
using Xunit;

namespace LinML.Runtime.Onnx.Tests;

public class EpGraphAssignmentTests
{
    private static string Fixture()
    {
        string model = Path.Combine(AppContext.BaseDirectory, "fixtures", "model.onnx");
        Assert.True(File.Exists(model), $"Fixture not copied to the test output: {model}");
        return model;
    }

    [Fact]
    public void Slots_match_the_managed_wrappers_own_OrtApi_layout()
    {
        // The wrapper mirrors OrtApi as a struct of function pointers in table order. Its last
        // entries precede the assignment block, so a matching index pins the counted slots: a
        // wrong slot would call an arbitrary native function.
        Type? ortApi = typeof(InferenceSession).Assembly.GetType("Microsoft.ML.OnnxRuntime.OrtApi");
        Assert.NotNull(ortApi);
        var fields = ortApi!.GetFields(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)
            .Select(f => f.Name)
            .ToList();
        Assert.Equal(EpGraphAssignment.SlotGetErrorMessage, fields.IndexOf("GetErrorMessage"));
        Assert.Equal(EpGraphAssignment.SlotReleaseStatus, fields.IndexOf("ReleaseStatus"));
        Assert.Equal(EpGraphAssignment.SlotCreateEnvWithOptions, fields.IndexOf("CreateEnvWithOptions"));

        // The assignment block follows CreateEnvWithOptions in the C header. Wrappers up to 1.32
        // end their mirror before it, so those slots are proven end to end by
        // Reports_every_fixture_node_on_the_cpu_ep (which calls all three); a wrapper that mirrors
        // them is checked here too.
        Assert.Equal(EpGraphAssignment.SlotCreateEnvWithOptions + 1, EpGraphAssignment.SlotSessionGetEpGraphAssignmentInfo);
        Assert.Equal(EpGraphAssignment.SlotSessionGetEpGraphAssignmentInfo + 1, EpGraphAssignment.SlotEpAssignedSubgraphGetEpName);
        Assert.Equal(EpGraphAssignment.SlotEpAssignedSubgraphGetEpName + 1, EpGraphAssignment.SlotEpAssignedSubgraphGetNodes);
        foreach (var (name, slot) in new[]
                 {
                     ("Session_GetEpGraphAssignmentInfo", EpGraphAssignment.SlotSessionGetEpGraphAssignmentInfo),
                     ("EpAssignedSubgraph_GetEpName", EpGraphAssignment.SlotEpAssignedSubgraphGetEpName),
                     ("EpAssignedSubgraph_GetNodes", EpGraphAssignment.SlotEpAssignedSubgraphGetNodes),
                 })
        {
            int index = fields.IndexOf(name);
            if (index >= 0)
            {
                Assert.Equal(slot, index);
            }
            else
            {
                // Not mirrored: then the mirror must end before this slot, never overlap it.
                Assert.True(fields.Count <= slot, $"{name} not mirrored, yet the mirror reaches slot {slot}");
            }
        }
    }

    [Fact]
    public void Reports_every_fixture_node_on_the_cpu_ep()
    {
        using var options = new SessionOptions();
        options.AddSessionConfigEntry(EpGraphAssignment.RecordConfigKey, "1");
        using var session = new InferenceSession(Fixture(), options);

        var counts = EpGraphAssignment.TryGetAssignedNodeCounts(session, out string? reason);

        Assert.True(counts is not null, reason);
        // MatMul+Add may fuse during basic optimization; either way every node is on CPU.
        Assert.Equal([ProviderId.Cpu.Value], counts!.Keys);
        Assert.InRange(counts[ProviderId.Cpu.Value], 1, 2);
    }

    [Fact]
    public void Unrecorded_session_reports_unavailable_instead_of_throwing()
    {
        using var session = new InferenceSession(Fixture());

        var counts = EpGraphAssignment.TryGetAssignedNodeCounts(session, out string? reason);

        Assert.Null(counts);
        Assert.False(string.IsNullOrWhiteSpace(reason));
    }

    [Theory]
    [InlineData("NvTensorRTRTXExecutionProvider", 0, 458, true)]   // the 2026-12-01 rehearsal case
    [InlineData("NvTensorRTRTXExecutionProvider", 102, 0, false)]  // fully on the provider
    [InlineData("CUDAExecutionProvider", 340, 62, false)]          // partial CPU fallback is normal
    [InlineData("CUDAExecutionProvider", 0, 0, false)]             // nothing recorded: no conclusion
    [InlineData("CPUExecutionProvider", 0, 5, false)]              // CPU is never nominal
    public void Claimed_no_nodes_only_when_provider_has_none_and_cpu_has_some(
        string provider, int providerNodes, int cpu, bool expected)
    {
        var counts = new Dictionary<string, int>();
        if (providerNodes > 0)
        {
            counts[provider] = providerNodes;
        }

        if (cpu > 0)
        {
            counts[ProviderId.Cpu.Value] = cpu;
        }

        Assert.Equal(expected, EpGraphAssignment.ClaimedNoNodes(counts, provider, out int cpuNodes));
        Assert.Equal(cpu, cpuNodes);
    }

    [Fact]
    public void Exception_message_avoids_unavailability_wording()
    {
        var ex = new ProviderClaimedNoNodesException("NvTensorRTRTXExecutionProvider", 458);
        Assert.Contains("claimed none of the model's nodes", ex.Message);
        Assert.DoesNotContain("not available", ex.Message, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("not applicable", ex.Message, StringComparison.OrdinalIgnoreCase);
    }
}
