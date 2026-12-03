# Deploy to Azure Container Apps

Everything lives in one resource group, `rg-movie-matcher` (UK South), defined
in [`infra/main.bicep`](../infra/main.bicep):

| Resource | Name | Notes |
|---|---|---|
| Log Analytics workspace | `log-movie-matcher` | 30-day retention |
| Container Apps environment | `cae-movie-matcher` | Consumption only |
| Container App | `movie-matcher` | public GHCR image, HTTPS, 0.5 vCPU / 1 GiB, 0–1 replicas |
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

Deploy:

```powershell
az deployment group create -g rg-movie-matcher -f infra/main.bicep `
  -p imageTag=434fa98 budgetEmail=you@example.com `
  --query properties.outputs.url.value -o tsv
```

The last line it prints is the app's URL. To get it again later:

```powershell
az containerapp show -n movie-matcher -g rg-movie-matcher --query properties.configuration.ingress.fqdn -o tsv
```

## 4. Deploy a new image

After a push to main, wait for the Image workflow to finish, then rerun the
deployment with the new short SHA. That keeps `main.bicep` as the single
source of truth:

```powershell
$tag = git rev-parse --short=7 HEAD
```

```powershell
az deployment group create -g rg-movie-matcher -f infra/main.bicep `
  -p imageTag=$tag budgetEmail=you@example.com
```

Check that it's serving the new commit:

```powershell
Invoke-RestMethod "https://$(az containerapp show -n movie-matcher -g rg-movie-matcher --query properties.configuration.ingress.fqdn -o tsv)/health"
```

## 5. View logs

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

## 6. Delete everything

Removes the app, environment, logs and budget:

```powershell
az group delete -n rg-movie-matcher
```
