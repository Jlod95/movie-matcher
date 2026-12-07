// Movie Matcher on Azure Container Apps (Consumption), scale to zero.
// Deploy into an existing resource group (see docs/deploy-azure.md):
//   az deployment group create -g rg-movie-matcher -f infra/main.bicep `
//     -p imageTag=<short SHA> budgetEmail=<you@example.com> anthropicApiKey=<key>

targetScope = 'resourceGroup'

@description('Azure region; defaults to the resource group\'s (UK South).')
param location string = resourceGroup().location

@description('Image tag on ghcr.io/jlod95/movie-matcher: the short commit SHA.')
param imageTag string

@description('Replicas kept running when idle: 0 = scale to zero (cold starts), 1 = always on.')
@minValue(0)
@maxValue(1)
param minReplicas int = 0

@description('Email address for budget alerts.')
param budgetEmail string

@secure()
@description('Anthropic API key for /explain, stored as a Container App secret. Empty = AI notes off (cached notes still shown).')
param anthropicApiKey string = ''

@description('Monthly budget, in the subscription\'s billing currency (CAD).')
param budgetAmount int = 25

@description('First day of the budget period; must be the first of a month.')
param budgetStartDate string = utcNow('yyyy-MM-01')

var name = 'movie-matcher'
var explainTable = 'explanations'
var preferencesTable = 'preferences'
// Built-in role: read and write table entities (no account keys involved).
var tableDataContributor = '0a9a7e1f-b9d0-4cc4-a60d-0319b160aaa3'
var apiKeySecret = empty(anthropicApiKey)
  ? []
  : [{ name: 'anthropic-api-key', value: anthropicApiKey }]
var apiKeyEnv = empty(anthropicApiKey)
  ? []
  : [{ name: 'ANTHROPIC_API_KEY', secretRef: 'anthropic-api-key' }]

resource logs 'Microsoft.OperationalInsights/workspaces@2023-09-01' = {
  name: 'log-${name}'
  location: location
  properties: {
    sku: { name: 'PerGB2018' }
    retentionInDays: 30
  }
}

// No workload profiles: a Consumption-only environment (no base charge).
resource environment 'Microsoft.App/managedEnvironments@2024-03-01' = {
  name: 'cae-${name}'
  location: location
  properties: {
    appLogsConfiguration: {
      destination: 'log-analytics'
      logAnalyticsConfiguration: {
        customerId: logs.properties.customerId
        sharedKey: logs.listKeys().primarySharedKey
      }
    }
  }
}

// Cache for AI notes. Shared-key access is off: only Entra ID sign-ins,
// i.e. the Container App's managed identity, can read or write it.
resource storage 'Microsoft.Storage/storageAccounts@2023-05-01' = {
  name: 'stmm${uniqueString(resourceGroup().id)}'
  location: location
  sku: { name: 'Standard_LRS' }
  kind: 'StorageV2'
  properties: {
    allowSharedKeyAccess: false
    allowBlobPublicAccess: false
    defaultToOAuthAuthentication: true
    minimumTlsVersion: 'TLS1_2'
    supportsHttpsTrafficOnly: true
  }
}

resource tableService 'Microsoft.Storage/storageAccounts/tableServices@2023-05-01' = {
  parent: storage
  name: 'default'
}

resource table 'Microsoft.Storage/storageAccounts/tableServices/tables@2023-05-01' = {
  parent: tableService
  name: explainTable
}

// Which of two chains visitors preferred: training data for the weights.
resource prefsTable 'Microsoft.Storage/storageAccounts/tableServices/tables@2023-05-01' = {
  parent: tableService
  name: preferencesTable
}

resource app 'Microsoft.App/containerApps@2024-03-01' = {
  name: name
  location: location
  identity: { type: 'SystemAssigned' }
  properties: {
    managedEnvironmentId: environment.id
    configuration: {
      ingress: {
        external: true
        targetPort: 8000
        transport: 'auto'
        allowInsecure: false // HTTP is redirected to HTTPS
      }
      // The image is public on GHCR, so no registry credentials.
      secrets: apiKeySecret
    }
    template: {
      containers: [
        {
          name: name
          image: 'ghcr.io/jlod95/movie-matcher:${imageTag}'
          resources: {
            cpu: json('0.5')
            memory: '1Gi'
          }
          env: concat(
            [
              { name: 'GIT_COMMIT', value: imageTag }
              { name: 'EXPLAIN_TABLE_ENDPOINT', value: storage.properties.primaryEndpoints.table }
              { name: 'EXPLAIN_TABLE_NAME', value: explainTable }
              { name: 'PREFERENCES_TABLE_NAME', value: preferencesTable }
            ],
            apiKeyEnv
          )
          probes: [
            // Check early and often so a cold start is marked ready as soon as
            // the app is up (data loading took 10-15 s on 0.5 vCPU). Allows
            // 3 + 10 x 2 = 23 s before a restart; 10 is the most failures
            // Container Apps accepts, so a slower start needs a longer period.
            {
              type: 'Startup'
              httpGet: { path: '/health', port: 8000 }
              initialDelaySeconds: 3
              periodSeconds: 2
              failureThreshold: 10
              timeoutSeconds: 3
            }
            {
              type: 'Readiness'
              httpGet: { path: '/health', port: 8000 }
              periodSeconds: 10
              failureThreshold: 3
              timeoutSeconds: 3
            }
            {
              type: 'Liveness'
              httpGet: { path: '/health', port: 8000 }
              periodSeconds: 30
              failureThreshold: 3
              timeoutSeconds: 5
            }
          ]
        }
      ]
      scale: {
        minReplicas: minReplicas
        maxReplicas: 1
      }
    }
  }
}

// Let the app's managed identity read and write the notes table.
resource appTableAccess 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(storage.id, app.id, tableDataContributor)
  scope: storage
  properties: {
    roleDefinitionId: subscriptionResourceId(
      'Microsoft.Authorization/roleDefinitions',
      tableDataContributor
    )
    principalId: app.identity.principalId
    principalType: 'ServicePrincipal'
  }
}

resource budget 'Microsoft.Consumption/budgets@2023-05-01' = {
  name: 'budget-${name}'
  properties: {
    category: 'Cost'
    amount: budgetAmount
    timeGrain: 'Monthly'
    timePeriod: { startDate: budgetStartDate }
    notifications: {
      actual50: {
        enabled: true
        operator: 'GreaterThanOrEqualTo'
        threshold: 50
        thresholdType: 'Actual'
        contactEmails: [budgetEmail]
      }
      actual80: {
        enabled: true
        operator: 'GreaterThanOrEqualTo'
        threshold: 80
        thresholdType: 'Actual'
        contactEmails: [budgetEmail]
      }
      actual100: {
        enabled: true
        operator: 'GreaterThanOrEqualTo'
        threshold: 100
        thresholdType: 'Actual'
        contactEmails: [budgetEmail]
      }
    }
  }
}

output url string = 'https://${app.properties.configuration.ingress.fqdn}'
