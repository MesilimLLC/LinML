using Xunit;

namespace LinML.Catalog.Tests;

public class TensorRtDefaultsTests
{
    private static string? NoEnv(string _) => null;

    [Fact]
    public void Adds_a_bounded_partition_search_when_the_caller_sets_none()
    {
        var merged = TensorRtDefaults.WithDefaults(null, NoEnv);

        Assert.Equal(TensorRtDefaults.MaxPartitionIterations, merged[TensorRtDefaults.MaxPartitionIterationsKey]);
        Assert.True(int.Parse(TensorRtDefaults.MaxPartitionIterations) < 1000, "must be tighter than ORT's default of 1000");
    }

    [Fact]
    public void Explicit_option_wins_and_other_options_pass_through()
    {
        var options = new Dictionary<string, string>
        {
            [TensorRtDefaults.MaxPartitionIterationsKey] = "1000",
            ["trt_fp16_enable"] = "1",
        };

        var merged = TensorRtDefaults.WithDefaults(options, NoEnv);

        Assert.Equal("1000", merged[TensorRtDefaults.MaxPartitionIterationsKey]);
        Assert.Equal("1", merged["trt_fp16_enable"]);
        Assert.Equal(2, merged.Count);
    }

    [Fact]
    public void Ort_environment_override_suppresses_the_default()
    {
        var merged = TensorRtDefaults.WithDefaults(null,
            name => name == TensorRtDefaults.MaxPartitionIterationsEnvVar ? "500" : null);

        Assert.False(merged.ContainsKey(TensorRtDefaults.MaxPartitionIterationsKey));
    }

    [Fact]
    public void Does_not_mutate_the_callers_dictionary()
    {
        var options = new Dictionary<string, string> { ["trt_fp16_enable"] = "1" };

        TensorRtDefaults.WithDefaults(options, NoEnv);

        Assert.Single(options);
    }
}
