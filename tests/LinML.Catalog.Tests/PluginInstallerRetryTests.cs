using System.Net;
using Xunit;

namespace LinML.Catalog.Tests;

/// <summary>
/// GitHub release downloads redirect to a signed asset URL that expires after five minutes, and the
/// redirect is cached, so CI saw <c>618 jwt:expired</c> on the published TensorRT-RTX WSL2 pin.
/// </summary>
public class PluginInstallerRetryTests
{
    /// <summary>Answers each request with the next status; success returns the wheel.</summary>
    private sealed class SequenceHandler(byte[] body, params int[] statuses) : HttpMessageHandler
    {
        public List<Uri?> Requests { get; } = [];

        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
        {
            Requests.Add(request.RequestUri);
            int status = statuses[Math.Min(Requests.Count - 1, statuses.Length - 1)];
            var response = new HttpResponseMessage((HttpStatusCode)status);
            if (status == 200)
            {
                response.Content = new ByteArrayContent(body);
            }

            return Task.FromResult(response);
        }
    }

    private static PluginInstaller Installer(HttpMessageHandler handler) =>
        new(handler) { RetryDelay = _ => TimeSpan.Zero };

    [Fact]
    public async Task Expired_signed_url_is_retried_from_the_pinned_url()
    {
        using var root = new TempDir();
        byte[] wheel = FakeWheel.Build();
        PluginPackageSpec spec = FakeWheel.Spec(wheel);
        var handler = new SequenceHandler(wheel, 618, 200);

        bool installed = await Installer(handler).InstallAsync(spec, root.Path, CancellationToken.None);

        Assert.True(installed);
        Assert.Equal(2, handler.Requests.Count);
        Assert.All(handler.Requests, uri => Assert.Equal(spec.WheelUrl, uri));
    }

    [Fact]
    public async Task Persistent_transient_failure_gives_up_after_the_attempt_budget()
    {
        using var root = new TempDir();
        byte[] wheel = FakeWheel.Build();
        var handler = new SequenceHandler(wheel, 503);

        var ex = await Assert.ThrowsAsync<HttpRequestException>(() =>
            Installer(handler).InstallAsync(FakeWheel.Spec(wheel), root.Path, CancellationToken.None));

        Assert.Equal(HttpStatusCode.ServiceUnavailable, ex.StatusCode);
        Assert.Equal(PluginInstaller.MaxDownloadAttempts, handler.Requests.Count);
    }

    [Fact]
    public async Task Non_transient_failure_is_not_retried()
    {
        using var root = new TempDir();
        byte[] wheel = FakeWheel.Build();
        var handler = new SequenceHandler(wheel, 404, 200);

        await Assert.ThrowsAsync<HttpRequestException>(() =>
            Installer(handler).InstallAsync(FakeWheel.Spec(wheel), root.Path, CancellationToken.None));

        Assert.Single(handler.Requests);
    }

    [Theory]
    [InlineData(618, true)]
    [InlineData(408, true)]
    [InlineData(429, true)]
    [InlineData(500, true)]
    [InlineData(501, false)] // Not Implemented is permanent
    [InlineData(503, true)]
    [InlineData(401, false)]
    [InlineData(403, false)]
    [InlineData(404, false)]
    public void Transient_statuses(int status, bool transient) =>
        Assert.Equal(transient, PluginInstaller.IsTransient((HttpStatusCode)status));

    [Fact]
    public void Published_plugin_pins_use_the_canonical_org()
    {
        foreach (PluginPackageSpec pin in new[] { KnownPlugins.TensorrtRtxWsl2, KnownPlugins.MigraphX })
        {
            Assert.StartsWith("https://github.com/MesilimLLC/LinML/releases/download/", pin.WheelUrl.ToString());
        }
    }
}
