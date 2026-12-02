using LinML.Catalog;
using LinML.Contracts;
using LinML.Policy;
using LinML.Runtime.Onnx;
using Microsoft.Extensions.DependencyInjection;

namespace LinML.Cli;

/// <summary>
/// Shared select-and-execute pipeline used by `run` (one-shot) and `serve`
/// (long-lived session). Selection, provider-scoped options, execution-time
/// fallback, and exit-code mapping live here so both commands behave identically.
/// </summary>
internal sealed record SelectionOutcome(
    SelectionDecision Decision,
    IReadOnlyList<ProviderId> Candidates);

/// <summary>Result of a full select+execute pass. ExitCode follows CLI conventions.</summary>
internal sealed record ExecutionOutcome(
    bool Success,
    int ExitCode,
    string? ErrorMessage,
    IReadOnlyList<TensorOutput>? Outputs,
    ProviderId SelectedProvider,
    TimeSpan Duration,
    List<FallbackStep> FallbackChain,
    List<DiagnosticEntry> Diagnostics,
    IReadOnlyList<NodePlacement>? NodePlacements = null,
    string? ArtifactUse = null);

/// <summary>Result of opening (but not running) a session, for `serve` startup.</summary>
internal sealed record OpenSessionOutcome(
    bool Success,
    int ExitCode,
    string? ErrorMessage,
    IInferenceSession? Session,
    ProviderId SelectedProvider,
    List<FallbackStep> FallbackChain);

internal static class InferencePipeline
{
    /// <summary>
    /// Rank the providers the runtime actually lists. Does not print or exit;
    /// callers map !Decision.Success to exit 3.
    /// </summary>
    public static SelectionOutcome Select(
        ServiceProvider services,
        ModelIdentity model,
        ProviderId? preferredProvider,
        bool requireProvider,
        IReadOnlyDictionary<string, string> epOptions)
    {
        var selector = services.GetRequiredService<ProviderSelector>();
        var fallbackPolicy = services.GetRequiredService<FallbackPolicy>();
        var discovery = services.GetRequiredService<IProviderDiscovery>();

        var request = new InferenceRequest
        {
            Model = model,
            Inputs = [],
            PreferredProvider = preferredProvider,
            RequireProvider = requireProvider,
            Options = epOptions
        };

        var report = discovery.Discover();
        var candidates = fallbackPolicy.BuildCandidateList(request, report.AvailableProviders);

        // A plugin that is not visible says why (failed to load, not loaded, ...), so the
        // selection failure and fallback messages carry the real reason, not just "not available".
        var unavailableReasons = new Dictionary<ProviderId, string>();
        foreach (var candidate in candidates)
        {
            if (!report.AvailableProviders.Contains(candidate)
                && KnownPlugins.All.Any(p => p.Id == candidate))
            {
                unavailableReasons[candidate] = UnavailableReason(candidate);
            }
        }

        var decision = selector.Select(new SelectionRequest
        {
            Candidates = candidates,
            RequireFirst = requireProvider,
            Model = model,
            UnavailableReasons = unavailableReasons
        });

        return new SelectionOutcome(decision, candidates);
    }

    /// <summary>
    /// Full one-shot execution: walk candidates from the selected provider,
    /// creating a session and running per attempt, with execution-time fallback
    /// for soft selection. Sessions are disposed per attempt.
    /// </summary>
    public static ExecutionOutcome Execute(
        ServiceProvider services,
        ModelIdentity model,
        List<TensorInput> inputs,
        ProviderId? preferredProvider,
        bool requireProvider,
        IReadOnlyDictionary<string, string> epOptions,
        IReadOnlyDictionary<string, string> epLibraries,
        bool profile)
    {
        var selection = Select(services, model, preferredProvider, requireProvider, epOptions);
        var (decision, candidates) = (selection.Decision, selection.Candidates);

        if (!decision.Success)
        {
            var errorMsg = FormatSelectionFailure(decision.FailureReason, preferredProvider);
            return new ExecutionOutcome(
                false, 3, errorMsg,
                null, preferredProvider ?? ProviderId.Cpu, TimeSpan.Zero, [], []);
        }

        var factory = services.GetRequiredService<IInferenceSessionFactory>();
        var diagnostics = new List<DiagnosticEntry>();
        var fallbackChain = decision.RejectedCandidates
            .Select(r => new FallbackStep { Provider = r.Provider, Reason = r.Reason })
            .ToList();

        var attemptOrder = candidates
            .SkipWhile(c => c != decision.SelectedProvider!)
            .ToList();

        foreach (var attempt in attemptOrder)
        {
            IInferenceSession? attemptSession;
            try
            {
                var attemptOptions = ProviderArgs.OptionsForProvider(epOptions, attempt);
                attemptSession = factory.CreateSession(
                    model, attempt, attemptOptions,
                    enableProfiling: profile, epLibraries: epLibraries);
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                if (requireProvider)
                {
                    return new ExecutionOutcome(
                        false, 3, RequiredProviderFailure(attempt, ex),
                        null, attempt, TimeSpan.Zero, fallbackChain, diagnostics);
                }
                fallbackChain.Add(new FallbackStep { Provider = attempt, Reason = ex.Message });
                continue;
            }

            using (attemptSession)
            {
                IReadOnlyList<TensorOutput> outputs;
                var stopwatch = System.Diagnostics.Stopwatch.StartNew();
                try
                {
                    outputs = attemptSession.Run(inputs);
                    stopwatch.Stop();
                }
                catch (Exception ex) when (!requireProvider && ex is not OperationCanceledException)
                {
                    fallbackChain.Add(new FallbackStep { Provider = attempt, Reason = ex.Message });
                    continue;
                }

                IReadOnlyList<NodePlacement> nodePlacements = profile
                    ? CollectProfile(attemptSession, diagnostics)
                    : [];
                return new ExecutionOutcome(
                    true, 0, null, outputs, attempt, stopwatch.Elapsed, fallbackChain, diagnostics, nodePlacements,
                    attemptSession.ArtifactUse);
            }
        }

        return new ExecutionOutcome(
            false, 1, AllProvidersFailedMessage(fallbackChain, "execution"),
            null, decision.SelectedProvider!, TimeSpan.Zero, fallbackChain, diagnostics, []);
    }

    /// <summary>
    /// Names every provider that was tried and why it failed. Without --require-provider the
    /// exception from a run is caught, so the reason is only kept in the chain; listing the
    /// providers alone would hide it.
    /// </summary>
    internal static string AllProvidersFailedMessage(IEnumerable<FallbackStep> chain, string phase = "execution") =>
        $"All providers failed at {phase}: " + string.Join("; ", chain.Select(f => $"{f.Provider}: {f.Reason}"));

    /// <summary>Ends profiling and records where the profile went and where each node ran.</summary>
    private static IReadOnlyList<NodePlacement> CollectProfile(
        IInferenceSession session,
        List<DiagnosticEntry> diagnostics)
    {
        var nodePlacements = session.EndProfiling();
        diagnostics.Add(new DiagnosticEntry
        {
            Phase = "profile",
            Message = $"ORT profile written to {session.ProfilePath}",
            Severity = DiagnosticSeverity.Info
        });
        foreach (var placement in nodePlacements)
        {
            diagnostics.Add(new DiagnosticEntry
            {
                Phase = "profile",
                Message = $"Node '{placement.NodeName}' ran on {placement.Provider}",
                Severity = DiagnosticSeverity.Info
            });
        }
        return nodePlacements;
    }

    /// <summary>
    /// Open (but do not run) a session for `serve` startup, walking candidates
    /// from the selected provider. The caller owns the returned session and
    /// must dispose it. No profiling: profiling ends a session's profiling
    /// state and is incompatible with session reuse.
    /// </summary>
    public static OpenSessionOutcome OpenSession(
        ServiceProvider services,
        ModelIdentity model,
        SelectionOutcome selection,
        bool requireProvider,
        IReadOnlyDictionary<string, string> epOptions,
        IReadOnlyDictionary<string, string> epLibraries)
    {
        var (decision, candidates) = (selection.Decision, selection.Candidates);

        if (!decision.Success)
        {
            return new OpenSessionOutcome(
                false, 3, $"Provider selection failed: {decision.FailureReason}",
                null, ProviderId.Cpu, []);
        }

        var factory = services.GetRequiredService<IInferenceSessionFactory>();
        var fallbackChain = decision.RejectedCandidates
            .Select(r => new FallbackStep { Provider = r.Provider, Reason = r.Reason })
            .ToList();

        var attemptOrder = candidates
            .SkipWhile(c => c != decision.SelectedProvider!)
            .ToList();

        foreach (var attempt in attemptOrder)
        {
            try
            {
                var attemptOptions = ProviderArgs.OptionsForProvider(epOptions, attempt);
                var session = factory.CreateSession(
                    model, attempt, attemptOptions, epLibraries: epLibraries);
                return new OpenSessionOutcome(true, 0, null, session, attempt, fallbackChain);
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                if (requireProvider)
                {
                    return new OpenSessionOutcome(
                        false, 3, RequiredProviderFailure(attempt, ex),
                        null, attempt, fallbackChain);
                }
                fallbackChain.Add(new FallbackStep { Provider = attempt, Reason = ex.Message });
            }
        }

        return new OpenSessionOutcome(
            false, 1, AllProvidersFailedMessage(fallbackChain, "session creation"),
            null, decision.SelectedProvider!, fallbackChain);
    }

    /// <summary>
    /// Why catalog plugin <paramref name="candidate"/> is not available. One this host cannot run
    /// gets no install hint: <see cref="ProviderArgs.ProviderUnavailableHint"/> says why instead.
    /// </summary>
    internal static string UnavailableReason(ProviderId candidate) =>
        ProviderListing.NotListedReason(candidate, installable: ProviderArgs.NotApplicableNote(candidate) is null);

    /// <summary>
    /// Exit-3 message for a required provider whose session could not be used. Neither case
    /// says the provider is unavailable: a provider that claimed no nodes is present and working,
    /// and one that fails to create a session for this model was never shown to be missing from
    /// the host (a host it cannot run on is reported during selection instead).
    /// </summary>
    internal static string RequiredProviderFailure(ProviderId attempt, Exception ex) =>
        ex is ProviderClaimedNoNodesException
            ? $"Required provider '{attempt}' cannot run this model: {ex.Message}"
            : $"Required provider '{attempt}' could not create a session for this model: {ex.Message}";

    internal static string FormatSelectionFailure(string? failureReason, ProviderId? preferredProvider)
    {
        var errorMsg = $"Provider selection failed: {failureReason ?? "Unknown reason"}";
        if (ProviderArgs.ProviderUnavailableHint(preferredProvider) is { } hint)
        {
            errorMsg += " " + hint;
        }
        return errorMsg;
    }
}
