param(
    [Parameter(Mandatory = $true)][string]$Baseline,
    [Parameter(Mandatory = $true)][string]$Candidate,
    [Parameter(Mandatory = $true)][string]$OutputDirectory,
    [ValidateRange(1, 101)][int]$Pairs = 9,
    [switch]$Nonlinear
)

$ErrorActionPreference = 'Stop'
$culture = [System.Globalization.CultureInfo]::InvariantCulture
if ($Pairs % 2 -eq 0) { throw 'Use an odd number of process pairs.' }
$executables = @{
    baseline = (Resolve-Path -LiteralPath $Baseline).Path
    candidate = (Resolve-Path -LiteralPath $Candidate).Path
}
$benchmarkArguments = @()
if ($Nonlinear) { $benchmarkArguments += '--nonlinear' }
$records = [System.Collections.Generic.List[object]]::new()
$raw = [System.Collections.Generic.List[string]]::new()

for ($pair = 1; $pair -le $Pairs; ++$pair) {
    $order = @('baseline', 'candidate')
    if ($pair % 2 -eq 0) { [array]::Reverse($order) }
    foreach ($variant in $order) {
        $executable = $executables[$variant]
        $output = & $executable @benchmarkArguments
        if ($LASTEXITCODE -ne 0) { throw "Benchmark failed for $variant in pair $pair." }
        $raw.Add("PAIR $pair $variant")
        $horizon = 0
        $observed = @()
        foreach ($line in $output) {
            $raw.Add($line)
            if ($line -match 'nodes (\d+),') {
                $horizon = [int]$Matches[1] - 1
            } elseif ($line -match 'horizon (\d+),') {
                $horizon = [int]$Matches[1]
            }
            if ($line -match '^Median ([0-9.]+) ms, range') {
                if ($horizon -le 0 -or $horizon -in $observed) {
                    throw "Unexpected horizon for $variant in pair $pair."
                }
                $records.Add([pscustomobject]@{
                    Pair = $pair
                    Variant = $variant
                    Horizon = $horizon
                    Milliseconds = [double]::Parse($Matches[1], $culture)
                })
                $observed += $horizon
            }
        }
        if ($observed.Count -ne 3) { throw "Incomplete benchmark for $variant in pair $pair." }
    }
}

$middle = [int](($Pairs - 1) / 2)
$summary = foreach ($group in $records | Group-Object Horizon | Sort-Object { [int]$_.Name }) {
    $baselineByPair = @($group.Group | Where-Object Variant -eq baseline | Sort-Object Pair)
    $candidateByPair = @($group.Group | Where-Object Variant -eq candidate | Sort-Object Pair)
    if ($baselineByPair.Count -ne $Pairs -or $candidateByPair.Count -ne $Pairs) {
        throw "Unmatched observations at horizon $($group.Name)."
    }
    $ratios = @(for ($i = 0; $i -lt $Pairs; ++$i) {
        $baselineByPair[$i].Milliseconds / $candidateByPair[$i].Milliseconds
    })
    $base = @($baselineByPair.Milliseconds | Sort-Object)
    $test = @($candidateByPair.Milliseconds | Sort-Object)
    [pscustomobject]@{
        Horizon = [int]$group.Name
        BaselineMedianMs = $base[$middle]
        CandidateMedianMs = $test[$middle]
        MedianPairedRatio = @($ratios | Sort-Object)[$middle]
        PairsFaster = @($ratios | Where-Object { $_ -gt 1 }).Count
        BaselineMinMs = $base[0]
        BaselineMaxMs = $base[-1]
        CandidateMinMs = $test[0]
        CandidateMaxMs = $test[-1]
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
