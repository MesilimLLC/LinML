namespace LinML.Cli;

/// <summary>
/// Aggregates per-node profile placements into a one-line placement summary:
/// how many nodes ran on the selected accelerator versus CPU, and which ops fell back.
/// </summary>
public static class PlacementSummary
{
    public static string Summarize(IReadOnlyList<LinML.Contracts.NodePlacement> placements, string? selectedProvider)
    {
        var byProvider = placements
            .GroupBy(p => p.Provider)
            .ToDictionary(g => g.Key, g => g.Count(), StringComparer.Ordinal);
        int total = placements.Count;
        string parts = string.Join(", ", byProvider.Select(kv => $"{kv.Value} on {kv.Key}"));

        var cpuFallbacks = placements
            .Where(p => p.Provider.Contains("CPU", StringComparison.OrdinalIgnoreCase))
            .Select(p => p.NodeName)
            .Distinct()
            .ToList();

        bool acceleratorSelected = selectedProvider is not null
            && !selectedProvider.Contains("CPU", StringComparison.OrdinalIgnoreCase);

        string fallbackText = acceleratorSelected && cpuFallbacks.Count > 0
            ? $"; CPU fallback: {string.Join(", ", cpuFallbacks)}"
            : string.Empty;
        return $"Placement: {total} node{(total == 1 ? "" : "s")} ({parts}){fallbackText}";
    }
}
