# Deploy to Azure Container Apps

Everything lives in one resource group, `rg-movie-matcher` (UK South), defined
in [`infra/main.bicep`](../infra/main.bicep):

| Resource | Name | Notes |
|---|---|---|
| Log Analytics workspace | `log-movie-matcher` | 30-day retention |
| Container Apps environment | `cae-movie-matcher` | Consumption only |
| Container App | `movie-matcher` | public GHCR image, HTTPS, 0.5 vCPU / 1 GiB, 0–1 replicas, system-assigned managed identity |
| Storage account | `stmm<unique id>` | Standard LRS; table `explanations` caches AI notes, table `preferences` holds visitors' chain picks; account keys disabled |
| Role assignment | on the storage account | lets the app's managed identity read and write table entities |
| Budget | `budget-movie-matcher` | 25/month in the billing currency; emails at 50/80/100% |

The app scales to zero when idle, so the first request after a quiet spell
waits for a cold start.

All commands are PowerShell, run from the project root. Lines ending in a
backtick continue on the next line.

## 1. Sign in

```powershell
az login
```

```powershell
az account show --query "{name:name, id:id, user:user.name}" -o table
```

If that's the wrong subscription: `az account set --subscription "<name or id>"`.

First time only, register the resource providers (takes a minute or two):

```powershell
az provider register --namespace Microsoft.App --wait
```

```powershell
az provider register --namespace Microsoft.OperationalInsights --wait
```

```powershell
az provider register --namespace Microsoft.Storage --wait
```

## 2. Create the resource group

```powershell
az group create -n rg-movie-matcher -l uksouth
```

## 3. Deploy

`imageTag` is the short commit SHA of an image that the Image workflow has
pushed to `ghcr.io/jlod95/movie-matcher`. The first run downloads the Bicep
CLI.

Preview what will be created (changes nothing):

```powershell
az deployment group what-if -g rg-movie-matcher -f infra/main.bicep `
  -p imageTag=434fa98 budgetEmail=you@example.com
```

Deploy. The Anthropic API key for AI notes goes in as a Container App
secret: the first line asks for it without showing what you type, and the
key is never written to a file or printed. Leave it empty to deploy with AI
notes off.

```powershell
$secure = Read-Host "Anthropic API key" -AsSecureString
```

```powershell
az deployment group create -g rg-movie-matcher -f infra/main.bicep `
  -p imageTag=434fa98 budgetEmail=you@example.com `
     anthropicApiKey="$([Net.NetworkCredential]::new('', $secure).Password)" `
  --query properties.outputs.url.value -o tsv
```

```powershell
Remove-Variable secure
```

The last line it prints is the app's URL. To get it again later:

```powershell
az containerapp show -n movie-matcher -g rg-movie-matcher --query properties.configuration.ingress.fqdn -o tsv
```

**Every** `az deployment group create` must include `anthropicApiKey`
(and `minReplicas=1` if always-on is wanted): a deployment without it
removes the secret and turns AI notes off. For a new image, use section 4,
which leaves the secret alone.

To replace the key later without a full deployment (for example after
rotating it):

```powershell
$secure = Read-Host "Anthropic API key" -AsSecureString
```

```powershell
az containerapp secret set -n movie-matcher -g rg-movie-matcher `
  --secrets anthropic-api-key="$([Net.NetworkCredential]::new('', $secure).Password)"
```

```powershell
Remove-Variable secure
```

```powershell
az containerapp revision restart -n movie-matcher -g rg-movie-matcher `
  --revision $(az containerapp show -n movie-matcher -g rg-movie-matcher --query properties.latestRevisionName -o tsv)
```

## 4. Deploy a new image

After a push to main, wait for the Image workflow to finish, then point the
app at the new short SHA. This keeps the secret, settings and replica count:

```powershell
$tag = git rev-parse --short=7 HEAD
```

```powershell
az containerapp update -n movie-matcher -g rg-movie-matcher `
  --image ghcr.io/jlod95/movie-matcher:$tag --set-env-vars GIT_COMMIT=$tag
```

Pass the same tag as `imageTag` on the next full deployment (section 3), or
that deployment will roll the image back.

Check that it's serving the new commit:

```powershell
Invoke-RestMethod "https://$(az containerapp show -n movie-matcher -g rg-movie-matcher --query properties.configuration.ingress.fqdn -o tsv)/health"
```

## 5. Always on (no cold starts)

By default the app scales to zero when idle, so the first request after a
quiet spell waits about 20 s. Keeping one replica running removes that wait
but is billed every second of the month, even when idle.

At UK South retail prices (December 2026, from
https://prices.azure.com/api/retail/prices), an idle 0.5 vCPU / 1 GiB replica
costs about US$15.77 (CA$22.56) a month: vCPU idle US$0.000004/s, memory
US$0.000004/GiB-s. Active time costs an extra US$0.054 (CA$0.08) per hour.
The monthly free grant (180,000 vCPU-s and 360,000 GiB-s per subscription,
shared by every container app in it) takes off at most about CA$3. That is
close to the CA$25 budget, so expect the 50% and 80% alerts each month.

Switch on:

```powershell
az containerapp update -n movie-matcher -g rg-movie-matcher --min-replicas 1
```

Switch back to scale to zero:

```powershell
az containerapp update -n movie-matcher -g rg-movie-matcher --min-replicas 0
```

The Bicep file has the same setting as a parameter, `minReplicas` (default
0). A deployment from section 3 or 4 sets it back to 0 unless you add
`minReplicas=1` to its `-p` list, so add it there while always-on is wanted.

## 6. View logs

App output (uvicorn), live:

```powershell
az containerapp logs show -n movie-matcher -g rg-movie-matcher --follow
```

Platform events (image pulls, probe failures, restarts):

```powershell
az containerapp logs show -n movie-matcher -g rg-movie-matcher --type system
```

Revisions and their state:

```powershell
az containerapp revision list -n movie-matcher -g rg-movie-matcher -o table
```

## 7. Export chain picks

Picks are in the `preferences` table. Account keys are off, so reading them
needs your own sign-in to have a data role on the storage account. One-off,
free:

```powershell
$st = az storage account list -g rg-movie-matcher --query "[0].name" -o tsv
```

```powershell
az role assignment create --role "Storage Table Data Reader" --assignee (az ad signed-in-user show --query id -o tsv) --scope (az storage account show -n $st -g rg-movie-matcher --query id -o tsv)
```

Then (the role can take a few minutes to apply):

```powershell
.venv\Scripts\python scripts/export_preferences.py --azure "https://$st.table.core.windows.net/"
```

It writes `data/raw/preferences.csv`. Without `--azure` it exports local
picks from `data/raw/preferences.jsonl` instead.

## 8. Delete everything

Removes the app, environment, logs and budget:

```powershell
az group delete -n rg-movie-matcher
```
