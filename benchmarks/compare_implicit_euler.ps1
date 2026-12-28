param(
    [Parameter(Mandatory = $true)][string]$Baseline,
    [Parameter(Mandatory = $true)][string]$Candidate,
    [Parameter(Mandatory = $true)][string]$OutputDirectory,
    [switch]$TimeDependent,
    [switch]$RejectionHeavy
)

$ErrorActionPreference = 'Stop'
$culture = [System.Globalization.CultureInfo]::InvariantCulture
$executables = @{
    baseline = (Resolve-Path -LiteralPath $Baseline).Path
    candidate = (Resolve-Path -LiteralPath $Candidate).Path
}
$arguments = @()
$dimensions = @(4, 8, 16, 32)
if ($TimeDependent -and $RejectionHeavy) { throw 'Select only one benchmark mode.' }
if ($TimeDependent) { $arguments += '--time-dependent' }
if ($RejectionHeavy) {
    $arguments += '--rejection-heavy'
    $dimensions += 64
}
$raw = [System.Collections.Generic.List[string]]::new()
$records = @{}
$pairs = 11

for ($pair = 1; $pair -le $pairs; ++$pair) {
    $order = @('baseline', 'candidate')
    if ($pair % 2 -eq 0) { [array]::Reverse($order) }
    foreach ($variant in $order) {
        $executable = $executables[$variant]
        $output = & $executable @arguments
        if ($LASTEXITCODE -ne 0) { throw "Benchmark failed for $variant in pair $pair." }
        $raw.Add("PAIR $pair $variant")
        $states = 0
        foreach ($line in $output) {
            $raw.Add($line)
            if ($line -match '^Implicit Euler .*states=(\d+),') { $states = [int]$Matches[1] }
            if ($line -match '^Median ([0-9.]+) ms, range') {
                $records["$pair/$variant/$states/time"] = [double]::Parse($Matches[1], $culture)
            }
            if ($line -match '^Accepted steps (\d+), Newton iterations (\d+), scaled endpoint error ([0-9.eE+-]+)(?:, rejected steps (\d+), RHS evaluations (\d+))?$') {
                $records["$pair/$variant/$states/check"] = [pscustomobject]@{
                    Accepted = [long]$Matches[1]
                    Iterations = [long]$Matches[2]
                    Error = [double]::Parse($Matches[3], $culture)
                    Rejected = if ($Matches.ContainsKey(4)) { [long]$Matches[4] } else { $null }
                    Rhs = if ($Matches.ContainsKey(5)) { [long]$Matches[5] } else { $null }
                }
            }
        }
    }
}

$summary = foreach ($states in $dimensions) {
    $base = [double[]]::new($pairs)
    $test = [double[]]::new($pairs)
    $ratios = [double[]]::new($pairs)
    $wins = 0
    $maxBaselineError = 0.
    $maxCandidateError = 0.
    for ($i = 0; $i -lt $pairs; ++$i) {
        $pair = $i + 1
        $first = $records["$pair/baseline/$states/check"]
        $second = $records["$pair/candidate/$states/check"]
        $base[$i] = $records["$pair/baseline/$states/time"]
        $test[$i] = $records["$pair/candidate/$states/time"]
        if (!$first -or !$second -or $base[$i] -le 0 -or $test[$i] -le 0 -or
            $first.Accepted -ne $second.Accepted -or $first.Iterations -ne $second.Iterations -or
            ($null -ne $first.Rejected -and $null -ne $second.Rejected -and $first.Rejected -ne $second.Rejected) -or
            [Math]::Abs($first.Error - $second.Error) -gt 1e-10) {
            throw "Missing or different numerical checks at $states states in pair $pair."
        }
        $maxBaselineError = [Math]::Max($maxBaselineError, $first.Error)
        $maxCandidateError = [Math]::Max($maxCandidateError, $second.Error)
        $ratios[$i] = $base[$i] / $test[$i]
        if ($ratios[$i] -gt 1) { ++$wins }
    }
    [array]::Sort($base)
    [array]::Sort($test)
    [array]::Sort($ratios)
    [pscustomobject]@{
        States = $states
        BaselineMedianMs = $base[5]
        CandidateMedianMs = $test[5]
        MedianPairedRatio = $ratios[5]
        PairsFaster = $wins
        BaselineMinMs = $base[0]
        BaselineMaxMs = $base[-1]
        CandidateMinMs = $test[0]
        CandidateMaxMs = $test[-1]
        AcceptedSteps = $first.Accepted
        RejectedSteps = $first.Rejected
        NewtonIterations = $first.Iterations
        BaselineRhs = $first.Rhs
        CandidateRhs = $second.Rhs
        BaselineMaxError = $maxBaselineError
        CandidateMaxError = $maxCandidateError
    }
}
New-Item -ItemType Directory -Path $OutputDirectory -Force | Out-Null
$raw | Set-Content -LiteralPath (Join-Path $OutputDirectory 'raw.txt') -Encoding utf8
$previousCulture = [System.Threading.Thread]::CurrentThread.CurrentCulture
try {
    [System.Threading.Thread]::CurrentThread.CurrentCulture = $culture
    $summary | Export-Csv -LiteralPath (Join-Path $OutputDirectory 'summary.csv') -NoTypeInformation
} finally {
    [System.Threading.Thread]::CurrentThread.CurrentCulture = $previousCulture
}
$summary
