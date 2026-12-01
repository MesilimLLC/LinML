using LinML.Cli.Commands;
using Microsoft.Extensions.DependencyInjection;
using System.CommandLine;

namespace LinML.Cli;

/// <summary>
/// LinML CLI entry point.
/// </summary>
public static class Program
{
    public static async Task<int> Main(string[] args)
    {
        // Vendored cuDNN / TensorRT must be loaded before ORT first opens a provider
        // library, so the CLI works without LD_LIBRARY_PATH from env-gpu-deps.sh.
        if (!IsInformationalInvocation(args))
        {
            // An explicit --root outranks LINML_DEPS and the default root.
            LinML.Catalog.GpuDependencyLoader.PreloadVendored(FindRootArgument(args));
        }

        await using var provider = BuildServices();

        var rootCommand = new RootCommand("LinML: Linux ONNX Runtime inference integration layer");

        // Global options (recursive = available on all subcommands)
        var jsonOption = new Option<bool>("--json")
        {
            Description = "Output machine-readable JSON to stdout",
            Recursive = true
        };
        rootCommand.Options.Add(jsonOption);

        // Subcommands
        rootCommand.Subcommands.Add(CatalogCommand.Create(jsonOption));
        rootCommand.Subcommands.Add(SetupCommand.Create(provider, jsonOption));
        rootCommand.Subcommands.Add(ProvidersCommand.Create(provider, jsonOption));
        rootCommand.Subcommands.Add(DoctorCommand.Create(provider, jsonOption));
        rootCommand.Subcommands.Add(ProbeCommand.Create(jsonOption));
        rootCommand.Subcommands.Add(RunCommand.Create(provider, jsonOption));
        rootCommand.Subcommands.Add(InspectCommand.Create(provider, jsonOption));
        rootCommand.Subcommands.Add(BenchCommand.Create(provider, jsonOption));
        rootCommand.Subcommands.Add(CompileCommand.Create(provider, jsonOption));
        rootCommand.Subcommands.Add(CacheCommand.Create(jsonOption));
        rootCommand.Subcommands.Add(PrepareCommand.Create(provider, jsonOption));
        rootCommand.Subcommands.Add(ServeCommand.Create(provider));

        // Version is built-in via RootCommand (--version)

        var parseResult = rootCommand.Parse(args);
        if (parseResult.Errors.Count > 0 && !IsInformationalInvocation(args))
        {
            // A usage error gets its message and the documented invalid-arguments exit code (2),
            // not the parser's full help dump.
            // "Required command" is a consequence when another error (e.g. an unknown command) already explains the failure.
            var errors = parseResult.Errors.Count > 1
                ? parseResult.Errors.Where(e => !e.Message.StartsWith("Required command was not provided", StringComparison.Ordinal))
                : parseResult.Errors;
            foreach (var error in errors)
            {
                Console.Error.WriteLine($"Error: {error.Message}");
            }
            Console.Error.WriteLine("Run 'linml --help' or 'linml <command> --help' for usage.");
            return 2;
        }

        return parseResult.Invoke();
    }

    /// <summary>The value of <c>--root</c> / <c>--root=</c> if present (the catalog install root).</summary>
    internal static string? FindRootArgument(string[] args)
    {
        for (int i = 0; i < args.Length; i++)
        {
            if (args[i] == "--root")
            {
                return i + 1 < args.Length && !string.IsNullOrWhiteSpace(args[i + 1]) ? args[i + 1] : null;
            }

            if (args[i].StartsWith("--root=", StringComparison.Ordinal))
            {
                string value = args[i]["--root=".Length..];
                return string.IsNullOrWhiteSpace(value) ? null : value;
            }
        }

        return null;
    }

    private static bool IsInformationalInvocation(string[] args) =>
        args.Length == 0
        || args.Any(a => a is "-h" or "--help" or "-?" or "--version");

    /// <summary>Builds the standard DI container. Thin wrapper over <see cref="ServiceRegistration.BuildServices"/>.</summary>
    internal static ServiceProvider BuildServices() => ServiceRegistration.BuildServices();
}
