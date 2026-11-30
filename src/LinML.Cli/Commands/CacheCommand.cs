using LinML.Catalog;
using LinML.Contracts;
using System.CommandLine;
using System.Globalization;
using System.Text.Json;

namespace LinML.Cli.Commands;

/// <summary>
/// `linml cache` — inspect and manage the compile/EP-context cache
/// (<c>~/.cache/linml/ep-context</c> by default). The cache holds AOT-compiled
/// artifacts written by `linml compile` (and warmed as a side effect of
/// `linml probe`), plus their sidecars, and any ORT ep.context blobs written at
/// session time. Deleting entries is always safe: artifact-aware sessions fall
/// back to the original model and ORT rewrites blobs on demand.
/// </summary>
public static class CacheCommand
{
    public static Command Create(Option<bool> jsonOption)
    {
        var cache = new Command("cache", "Inspect and manage the compile/EP-context cache (default ~/.cache/linml)");
        cache.Subcommands.Add(CreateList(jsonOption));
        cache.Subcommands.Add(CreateDelete(jsonOption, "prune", requireFilter: true,
            "Delete compiled artifacts and EP-context blobs matching a filter (--older-than and/or --provider)"));
        cache.Subcommands.Add(CreateDelete(jsonOption, "clear", requireFilter: false,
            "Delete all cached artifacts (optionally narrowed by --provider)"));
        return cache;
    }

    // ---------- list ----------

    private static Command CreateList(Option<bool> jsonOption)
    {
        var command = new Command("list", "List cached artifacts (sizes, age, provenance)");
        var providerOption = ProviderOption();
        var rootOption = CacheRootOption();
        command.Options.Add(providerOption);
        command.Options.Add(rootOption);

        command.SetAction(parseResult =>
        {
            string root = ResolveCacheRoot(parseResult.GetValue(rootOption));
            bool json = parseResult.GetValue(jsonOption);
            var (providerFilter, providerError) = ResolveProviderFilter(parseResult.GetValue(providerOption));
            if (providerError is not null)
            {
                Console.Error.WriteLine($"Error: {providerError}");
                return 2;
            }

            var entries = Select(EpContextCacheScanner.ScanCache(root), providerFilter);
            if (json)
            {
                WriteJson(new
                {
                    root,
                    count = entries.Count,
                    totalBytes = entries.Sum(e => e.Bytes),
                    entries = entries.Select(EntryJson).ToArray()
                });
                return 0;
            }

            if (entries.Count == 0)
            {
                Console.WriteLine($"Cache is empty{(providerFilter is null ? "" : $" for provider '{providerFilter}'")} (root: {root})");
                return 0;
            }
            PrintTable(entries);
            Console.WriteLine($"{entries.Count} artifact(s), {FormatBytes(entries.Sum(e => e.Bytes))} total (root: {root})");
            return 0;
        });
        return command;
    }

    // ---------- prune / clear ----------

    private static Command CreateDelete(Option<bool> jsonOption, string name, bool requireFilter, string description)
    {
        var command = new Command(name, description);
        var providerOption = ProviderOption();
        var rootOption = CacheRootOption();
        var olderThanOption = new Option<double?>("--older-than") { Description = "Only artifacts older than this many days" };
        var dryRunOption = new Option<bool>("--dry-run") { Description = "Print what would be deleted without deleting anything" };
        var yesOption = new Option<bool>("--yes") { Description = "Delete without asking for confirmation" };
        command.Options.Add(providerOption);
        command.Options.Add(rootOption);
        command.Options.Add(olderThanOption);
        command.Options.Add(dryRunOption);
        command.Options.Add(yesOption);

        command.SetAction(parseResult =>
        {
            double? olderThan = parseResult.GetValue(olderThanOption);
            var (providerFilter, providerError) = ResolveProviderFilter(parseResult.GetValue(providerOption));
            if (providerError is not null)
            {
                Console.Error.WriteLine($"Error: {providerError}");
                return 2;
            }
            if (olderThan is < 0)
            {
                Console.Error.WriteLine("Error: --older-than must be >= 0 (days)");
                return 2;
            }
            bool dryRun = parseResult.GetValue(dryRunOption);
            bool yes = parseResult.GetValue(yesOption);
            bool json = parseResult.GetValue(jsonOption);
            string root = ResolveCacheRoot(parseResult.GetValue(rootOption));

            if (requireFilter && olderThan is null && providerFilter is null)
            {
                Console.Error.WriteLine("Error: prune needs --older-than <days> and/or --provider; use 'linml cache clear' to remove everything");
                return 2;
            }

            var entries = Select(EpContextCacheScanner.ScanCache(root), providerFilter);
            if (olderThan is { } days)
            {
                DateTime cutoff = DateTime.UtcNow.AddDays(-days);
                entries = entries.Where(e => e.LastWriteUtc < cutoff).ToList();
            }

            long totalBytes = entries.Sum(e => e.Bytes);

            if (json && !yes && !dryRun)
            {
                Console.Error.WriteLine("Error: refusing to delete without --yes (or --dry-run) in --json mode");
                return 2;
            }
            if (!yes && !dryRun && Console.IsInputRedirected)
            {
                Console.Error.WriteLine($"Error: refusing to delete {entries.Count} artifact(s) without --yes (stdin is not interactive)");
                return 2;
            }

            if (!dryRun && !yes)
            {
                if (entries.Count == 0)
                {
                    Console.WriteLine("Nothing to delete.");
                    return 0;
                }
                if (!ConfirmDeletion(entries.Count, totalBytes, Console.In, Console.Out))
                {
                    Console.WriteLine("Aborted; nothing deleted.");
                    return 0;
                }
            }

            if (dryRun)
            {
                if (json)
                {
                    WriteJson(new { dryRun = true, matched = entries.Count, deleted = 0, bytesFreed = 0L, entries = entries.Select(EntryJson).ToArray() });
                }
                else
                {
                    foreach (var e in entries)
                    {
                        Console.WriteLine($"[dry-run] would delete {e.Path} ({FormatBytes(e.Bytes)})");
                    }
                    Console.WriteLine($"[dry-run] {entries.Count} artifact(s), {FormatBytes(totalBytes)} would be deleted");
                }
                return 0;
            }

            var result = EpContextCacheScanner.DeleteArtifacts(root, entries);
            if (json)
            {
                WriteJson(new
                {
                    dryRun = false,
                    matched = entries.Count,
                    deleted = result.Deleted,
                    bytesFreed = result.BytesFreed,
                    errors = result.Errors,
                    entries = entries.Select(EntryJson).ToArray(),
                });
            }
            else
            {
                foreach (var e in entries)
                {
                    Console.WriteLine($"deleted {e.Path} ({FormatBytes(e.Bytes)})");
                }
                Console.WriteLine($"Deleted {result.Deleted} file(s), freed {FormatBytes(result.BytesFreed)}");
                foreach (string error in result.Errors)
                {
                    Console.Error.WriteLine($"Warning: {error}");
                }
            }
            return result.Errors.Count > 0 ? 1 : 0;
        });
        return command;
    }

    // ---------- shared helpers ----------

    internal static bool ConfirmDeletion(int count, long bytes, TextReader input, TextWriter output)
    {
        output.WriteLine($"About to delete {count} artifact file(s), {FormatBytes(bytes)}, from the cache.");
        output.Write("Type 'yes' to continue: ");
        string? answer = input.ReadLine()?.Trim();
        return string.Equals(answer, "yes", StringComparison.OrdinalIgnoreCase)
            || string.Equals(answer, "y", StringComparison.OrdinalIgnoreCase);
    }

    private static Option<string?> ProviderOption() => new("--provider")
    {
        Description = "Only artifacts for this provider (alias like 'cuda'/'trt-rtx', or a raw EP name)"
    };

    private static Option<string?> CacheRootOption() => new("--cache-root")
    {
        Description = "Cache root to inspect (default: $XDG_CACHE_HOME/linml or ~/.cache/linml)"
    };

    private static string ResolveCacheRoot(string? overrideRoot) =>
        string.IsNullOrWhiteSpace(overrideRoot) ? EpContextCache.CacheRoot() : Path.GetFullPath(overrideRoot);

    /// <summary>
    /// Resolve --provider into (filter, null) or (null, error). A missing flag means no filter;
    /// an unknown or whitespace-only value is a usage error, never a silent match-everything.
    /// </summary>
    private static (string? Filter, string? Error) ResolveProviderFilter(string? providerArg)
    {
        if (providerArg is null)
        {
            return (null, null);
        }
        string trimmed = providerArg.Trim();
        if (trimmed.Length == 0)
        {
            return (null, "--provider must not be empty (omit it to select all providers)");
        }
        try
        {
            return (ProviderArgs.ParseProvider(trimmed)?.Value ?? trimmed, null);
        }
        catch (ArgumentException ex)
        {
            return (null, ex.Message);
        }
    }

    private static List<CacheArtifact> Select(IReadOnlyList<CacheArtifact> entries, string? filter) =>
        filter is null
            ? entries.ToList()
            : entries.Where(e => string.Equals(e.Provider, filter, StringComparison.OrdinalIgnoreCase)).ToList();

    private static object EntryJson(CacheArtifact e) => new
    {
        path = e.Path,
        provider = e.Provider,
        optionsDigest = e.OptionsDigest,
        pluginBuildDigest = e.PluginBuildDigest,
        ortVersion = e.OrtVersion,
        kind = e.Kind == CacheArtifactKind.CompiledArtifact ? "compiled" : "ep-context",
        digest = e.Digest,
        bytes = e.Bytes,
        lastWriteUtc = e.LastWriteUtc,
        sidecar = e.SidecarUnreadable ? "unreadable" : e.Sidecar is null ? null : "ok",
        modelPath = e.Sidecar?.ModelPath,
        modelDigest = e.Sidecar?.ModelDigest,
        options = e.Sidecar?.Options,
        createdUtc = e.Sidecar?.CreatedUtc,
        linmlVersion = e.Sidecar?.LinmlVersion,
    };

    private static void PrintTable(IReadOnlyList<CacheArtifact> entries)
    {
        Console.WriteLine($"{"PROVIDER",-31} {"KIND",-11} {"ORT",-8} {"DIGEST",-14} {"SIZE",-9} {"AGE",-7} DETAIL");
        foreach (var e in entries)
        {
            string kind = e.Kind == CacheArtifactKind.CompiledArtifact ? "compiled" : "ep-context";
            string detail = e.Sidecar?.ModelPath
                ?? (e.SidecarUnreadable ? "(sidecar unreadable)" : e.Kind == CacheArtifactKind.CompiledArtifact ? "(no sidecar)" : "(ORT ep.context blob)");
            if (e.Sidecar?.Options is { Count: > 0 } options)
            {
                detail += $" [opt: {string.Join(",", options.Select(kv => kv.Key + "=" + kv.Value))}]";
            }
            else if (e.OptionsDigest is not null)
            {
                detail += $" [opt:{e.OptionsDigest[..12]}]";
            }
            if (e.PluginBuildDigest is not null)
            {
                detail += $" [bld:{e.PluginBuildDigest[..12]}]";
            }
            Console.WriteLine($"{Truncate(e.Provider, 31),-31} {kind,-11} {Truncate(e.OrtVersion, 8),-8} {e.Digest[..Math.Min(12, e.Digest.Length)],-14} {FormatBytes(e.Bytes),-9} {FormatAge(e.LastWriteUtc),-7} {detail}");
        }
    }

    private static string Truncate(string value, int max) => value.Length <= max ? value : value[..(max - 1)] + "…";

    private static string FormatBytes(long bytes) =>
        bytes >= 1L << 30 ? $"{bytes / (double)(1L << 30):F1} GB"
        : bytes >= 1L << 20 ? $"{bytes / (double)(1L << 20):F1} MB"
        : bytes >= 1L << 10 ? $"{bytes / (double)(1L << 10):F1} KB"
        : $"{bytes} B";

    private static string FormatAge(DateTime utc)
    {
        var d = DateTime.UtcNow - utc;
        if (d.TotalDays >= 1) return $"{(int)d.TotalDays}d";
        if (d.TotalHours >= 1) return $"{(int)d.TotalHours}h";
        if (d.TotalMinutes >= 1) return $"{(int)d.TotalMinutes}m";
        return "now";
    }

    private static void WriteJson(object payload) =>
        Console.WriteLine(JsonSerializer.Serialize(payload, new JsonSerializerOptions { WriteIndented = false }));
}
