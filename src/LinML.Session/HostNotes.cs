using System.Runtime.InteropServices;
using LinML.Catalog;
using LinML.Contracts;

namespace LinML.Cli;

/// <summary>
/// Host-capability probes and notes shared by the CLI and provider arguments.
/// Lives in LinML.Session so both can use it without pulling in the command layer.
/// </summary>
internal static class HostNotes
{
    /// <summary>True when the host shows an AMD GPU with ROCm (kfd device plus userspace).</summary>
    internal static bool ProbeAmdRocm()
    {
        bool hasKfd = Directory.Exists("/sys/class/kfd") || File.Exists("/dev/kfd");
        bool hasRocmUserspace = Directory.Exists("/opt/rocm")
            || File.Exists("/opt/rocm/lib/libmigraphx_c.so.3")
            || File.Exists("/opt/rocm/lib/libmigraphx_c.so")
            || IsCommandOnPath("rocm-smi");
        return hasKfd && hasRocmUserspace;
    }

    internal static string? PlatformNote(PluginPackageSpec spec) =>
        OperatingSystem.IsLinux()
            ? ArchitectureNote(spec, RuntimeInformation.ProcessArchitecture.ToString().ToLowerInvariant())
            : $"available for linux-{spec.Architecture} only; this host is {RuntimeInformation.OSDescription}.";

    /// <summary>
    /// Why a plugin cannot run on a host of <paramref name="hostArchitecture"/> (<c>x64</c> or <c>arm64</c>),
    /// or null when its architecture matches. The wording fits "{plugin}: ..." in command output.
    /// </summary>
    internal static string? ArchitectureNote(PluginPackageSpec spec, string hostArchitecture) =>
        string.Equals(spec.Architecture, hostArchitecture, StringComparison.OrdinalIgnoreCase)
            ? null
            : $"available for linux-{spec.Architecture} only; this host is {hostArchitecture}, so it will not run here.";

    /// <summary>
    /// Why a plugin will not run on this host, or null when no hardware gap is known.
    /// Only MIGraphX is gated here: it needs an AMD GPU with ROCm, not an AMD CPU.
    /// </summary>
    internal static string? MigraphXHardwareNote(ProviderId id, bool amdRocm) =>
        id == ProviderId.MigraphX && !amdRocm
            ? "needs an AMD GPU with ROCm (/dev/kfd and /opt/rocm); not detected on this host, so it will not run here"
            : null;

    internal static bool IsCommandOnPath(string command)
    {
        string? pathEnv = Environment.GetEnvironmentVariable("PATH");
        if (string.IsNullOrWhiteSpace(pathEnv))
        {
            return false;
        }

        var separator = OperatingSystem.IsWindows() ? ';' : ':';
        foreach (var dir in pathEnv.Split(separator, StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            try
            {
                if (File.Exists(Path.Combine(dir, command)))
                {
                    return true;
                }
            }
            catch
            {
                // ignore invalid path entries
            }
        }
        return false;
    }
}
