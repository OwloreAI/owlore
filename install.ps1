# Installs the owlore command for this user on Windows, in PowerShell. The copy attached to a release knows its repository:
#   irm https://github.com/OwloreAI/owlore/releases/latest/download/install.ps1 | iex
# It takes the latest release from GitHub, checks it against the digest GitHub publishes, puts one file in
# %LOCALAPPDATA%\Owlore\bin (or OWLORE_BIN) and adds that folder to this user's PATH. No administrator rights are asked for.
& {
  $ErrorActionPreference = 'Stop'; $ProgressPreference = 'SilentlyContinue'; $repo = if ($env:OWLORE_REPO) { $env:OWLORE_REPO } else { '@REPO@' }
  if ($repo[0] -eq '@') { throw 'owlore: set OWLORE_REPO to the GitHub repository of the releases, such as owner/owlore' }
  [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
  $api = if ($env:OWLORE_API) { $env:OWLORE_API } else { 'https://api.github.com' }
  $r = Invoke-RestMethod "$api/repos/$repo/releases/latest" -Headers @{ 'User-Agent' = 'owlore-install' }; $tag = $r.tag_name
  $name = "owlore-$tag-x86_64-pc-windows-msvc"; $a = $r.assets | Where-Object { $_.name -eq "$name.zip" }
  if (-not $a) { throw "owlore: $tag has no file for Windows yet." }
  if (-not $a.digest) { throw 'owlore: GitHub published no digest for this file, so it cannot be checked. Nothing was installed.' }
  Write-Host "Owlore $tag for Windows, $([math]::Round($a.size / 1MB)) MB"
  $tmp = Join-Path ([IO.Path]::GetTempPath()) ("owlore-" + [guid]::NewGuid()); New-Item -ItemType Directory $tmp | Out-Null
  try {
    $zip = Join-Path $tmp "$name.zip"; Invoke-WebRequest $a.browser_download_url -OutFile $zip -UseBasicParsing
    if (('sha256:' + (Get-FileHash $zip -Algorithm SHA256).Hash.ToLower()) -ne $a.digest) { throw 'owlore: the file does not match what GitHub published. Nothing was installed.' }
    Expand-Archive $zip $tmp; $bin = if ($env:OWLORE_BIN) { $env:OWLORE_BIN } else { Join-Path $env:LOCALAPPDATA 'Owlore\bin' }; New-Item -ItemType Directory -Force $bin | Out-Null; $exe = Join-Path $bin 'owlore.exe'
    # a program that is running cannot be written over, but it can be moved aside
    if (Test-Path $exe) { Remove-Item "$exe.old" -Force -ErrorAction SilentlyContinue; Rename-Item $exe 'owlore.exe.old' -Force }
    Copy-Item (Join-Path $tmp "$name\owlore.exe") $exe -Force; Remove-Item "$exe.old" -Force -ErrorAction SilentlyContinue
    if (-not $env:OWLORE_UPDATE) {
      $p = [string][Environment]::GetEnvironmentVariable('Path', 'User'); if (($p -split ';') -notcontains $bin) { [Environment]::SetEnvironmentVariable('Path', (($p.TrimEnd(';') + ';' + $bin).TrimStart(';')), 'User') }
      if (($env:Path -split ';') -notcontains $bin) { $env:Path += ";$bin" }
    }
    Write-Host "Installed in $exe"; Write-Host 'Type: owlore'
  } finally { Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue }
}
