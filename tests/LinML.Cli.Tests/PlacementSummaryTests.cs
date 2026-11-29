using LinML.Cli;
using LinML.Contracts;
using Xunit;

namespace LinML.Cli.Tests;

public class PlacementSummaryTests
{
    private static NodePlacement Node(string name, string provider) =>
        new() { NodeName = name, Provider = provider };

    [Fact]
    public void All_on_accelerator_reports_no_fallback()
    {
        var summary = PlacementSummary.Summarize(
            [Node("MatMul", "CUDAExecutionProvider"), Node("Add", "CUDAExecutionProvider")],
            "CUDAExecutionProvider");
        Assert.Contains("2 nodes", summary);
        Assert.Contains("2 on CUDAExecutionProvider", summary);
        Assert.DoesNotContain("fallback", summary);
    }

    [Fact]
    public void Cpu_nodes_while_accelerator_selected_are_reported_as_fallback()
    {
        var summary = PlacementSummary.Summarize(
            [Node("MatMul", "CUDAExecutionProvider"), Node("FullyConnected", "CPUExecutionProvider")],
            "CUDAExecutionProvider");
        Assert.Contains("CPU fallback: FullyConnected", summary);
    }

    [Fact]
    public void Cpu_provider_selection_is_not_a_fallback()
    {
        var summary = PlacementSummary.Summarize(
            [Node("MatMul", "CPUExecutionProvider")],
            "CPUExecutionProvider");
        Assert.DoesNotContain("fallback", summary);
    }

    [Fact]
    public void Duplicate_op_types_are_listed_once()
    {
        var summary = PlacementSummary.Summarize(
            [Node("Add", "CPUExecutionProvider"), Node("Add", "CPUExecutionProvider"), Node("MatMul", "CUDAExecutionProvider")],
            "CUDAExecutionProvider");
        Assert.Equal(1, summary.Split("Add").Length - 1);
        Assert.Contains("CPU fallback: Add", summary);
    }
}
