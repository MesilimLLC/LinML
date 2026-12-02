namespace LinML.Contracts;

/// <summary>
/// Values of <see cref="IInferenceSession.ArtifactUse"/> and <see cref="InferenceResult.ArtifactUse"/>.
/// </summary>
public static class ArtifactUseStates
{
    /// <summary>ORT loaded a compiled artifact for this session's key.</summary>
    public const string Used = "used";

    /// <summary>A compiled artifact existed for this key, but ORT refused it. The session runs the original model.</summary>
    public const string Rejected = "rejected";

    /// <summary>No usable compiled artifact existed for this key, so the session runs the original model.</summary>
    public const string None = "none";
}
