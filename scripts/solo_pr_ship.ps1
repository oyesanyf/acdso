<#
.SYNOPSIS
    Solo-developer safe PR & ship script strictly scoped to oyesanyf/acdso.
.DESCRIPTION
    Enforces Repository Boundary Protocol (fail-closed if repo root or origin
    does not match oyesanyf/acdso), Zero-Touch PATH safety, and UTF-8 file-based
    Git/GitHub CLI payloads (Zero Funny Characters).
#>
[CmdletBinding()]
param(
    [string]$Title = "",
    [string]$Body = "",
    [string[]]$Paths = @(),
    [switch]$AllowMainDirectPush,
    [switch]$SkipChecks
)

$ErrorActionPreference = "Stop"

# 1. Fail-closed Repository Boundary Verification (ZERO fallback slugs)
$ExpectedRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$GitRootRaw = (git rev-parse --show-toplevel 2>&1).Trim()
if ($LASTEXITCODE -ne 0) {
    throw "FAIL-CLOSED: Not inside a valid git repository."
}
$GitRoot = (Resolve-Path $GitRootRaw).Path
if ($GitRoot.TrimEnd('\','/') -ine $ExpectedRoot.TrimEnd('\','/')) {
    throw "FAIL-CLOSED: Repository root mismatch. Expected '$ExpectedRoot', got '$GitRoot'."
}

$OriginUrl = (git remote get-url origin 2>&1).Trim()
if ($LASTEXITCODE -ne 0 -or $OriginUrl -notmatch 'github\.com[:/]oyesanyf/acdso(\.git)?$') {
    throw "FAIL-CLOSED: Remote origin '$OriginUrl' does not match required repository 'oyesanyf/acdso'."
}

# 2. Static Zero-Touch PATH safety check on WiX sources
Get-ChildItem -Path (Join-Path $GitRoot "packaging") -Include *.wxs,*.wxi -Recurse -ErrorAction SilentlyContinue | ForEach-Object {
    $raw = Get-Content -Path $_.FullName -Raw -Encoding UTF8
    if ($raw -match '<\s*Environment\b') {
        throw "SECURITY VIOLATION: Forbidden <Environment> tag found in $($_.FullName)."
    }
}

$Branch = (git rev-parse --abbrev-ref HEAD).Trim()
if ($Branch -ne "main") {
    Write-Host "[solo_pr_ship] Currently on branch '$Branch'; pushing directly."
    git push -u origin $Branch
    exit $LASTEXITCODE
}

# 3. Stage explicit paths if provided (never blindly stages legacy deleted archives/reports)
if ($Paths.Count -gt 0) {
    git add -- @Paths
    if ($LASTEXITCODE -ne 0) { throw "git add failed." }
}

$Staged = git diff --cached --name-only
if ($Staged) {
    if (-not $Title) {
        $Title = "chore(acdso): incremental verified update"
    }
    $MsgFile = Join-Path $env:TEMP ("acdso_commit_msg_" + [guid]::NewGuid().ToString("N") + ".txt")
    try {
        [System.IO.File]::WriteAllText($MsgFile, $Title + "`n", (New-Object System.Text.UTF8Encoding($false)))
        $env:ACDSO_SKIP_POST_COMMIT = "1"
        git -c user.name="Femi Oyesanya" -c user.email="femi.oyesanya@patientpoint.com" commit -F $MsgFile
        if ($LASTEXITCODE -ne 0) { throw "git commit failed." }
    } finally {
        Remove-Item Env:ACDSO_SKIP_POST_COMMIT -ErrorAction SilentlyContinue
        Remove-Item $MsgFile -Force -ErrorAction SilentlyContinue
    }
}

# Check commits ahead of origin/main
git fetch origin main --quiet
$AheadCount = [int]((git rev-list --count origin/main..HEAD).Trim())
if ($AheadCount -le 0) {
    Write-Host "[solo_pr_ship] Nothing ahead of origin/main to ship."
    exit 0
}

$LastSubject = (git log -1 --pretty=%s).Trim()
if (-not $Title) { $Title = $LastSubject }

if ($AllowMainDirectPush) {
    Write-Host "[solo_pr_ship] Pushing $AheadCount commit(s) directly to origin/main..."
    git push origin main
    exit $LASTEXITCODE
}

# 4. Solo-PR branch creation + GitHub CLI PR + auto-review-bot squash merge
$GhCmd = Get-Command gh -ErrorAction SilentlyContinue
if (-not $GhCmd) {
    throw "GitHub CLI (gh) not found. Install gh or pass -AllowMainDirectPush."
}

$Stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$PrBranch = "pr/solo-$Stamp"
Write-Host "[solo_pr_ship] Moving $AheadCount commit(s) to branch '$PrBranch' for PR review..."

git checkout -b $PrBranch
if ($LASTEXITCODE -ne 0) { throw "Failed to create PR branch $PrBranch" }

try {
    git push -u origin $PrBranch
    if ($LASTEXITCODE -ne 0) { throw "Failed to push $PrBranch" }

    $BodyText = if ($Body) { $Body } else {
        "## Solo-Developer Automated Ship (`oyesanyf/acdso`)`n`n- Commits: $AheadCount`n- Verified Zero-Touch PATH & repository boundary invariants.`n"
    }
    $BodyFile = Join-Path $env:TEMP ("acdso_pr_body_" + [guid]::NewGuid().ToString("N") + ".md")
    try {
        [System.IO.File]::WriteAllText($BodyFile, $BodyText, (New-Object System.Text.UTF8Encoding($false)))
        $PrUrl = (& gh pr create --repo oyesanyf/acdso --base main --head $PrBranch --title $Title --body-file $BodyFile)
        if ($LASTEXITCODE -ne 0) { throw "gh pr create failed" }
        Write-Host "[solo_pr_ship] Created PR: $PrUrl"
    } finally {
        Remove-Item $BodyFile -Force -ErrorAction SilentlyContinue
    }

    if (-not $SkipChecks) {
        Write-Host "[solo_pr_ship] Waiting for PR checks to pass..."
        & gh pr checks $PrBranch --repo oyesanyf/acdso --watch
        if ($LASTEXITCODE -ne 0) {
            throw "PR checks failed on $PrBranch. Fix failures before merging."
        }
    }

    & gh pr merge $PrBranch --repo oyesanyf/acdso --squash --delete-branch
    if ($LASTEXITCODE -ne 0) {
        throw "gh pr merge failed on $PrBranch"
    }

    git checkout main
    git reset --hard origin/main
    git pull --ff-only origin main
    Write-Host "[solo_pr_ship] PR merged and local main synced."
} catch {
    Write-Warning "[solo_pr_ship] Error during PR shipping on ${PrBranch}: $_"
    throw
}
