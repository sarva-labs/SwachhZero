{{/*
Expand the name of the chart.
*/}}
{{- define "swachhzero.name" -}}
{{- default .Chart.Name .Values.global.nameOverride | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/*
Create a default fully qualified app name.
We truncate at 63 chars because some Kubernetes name fields are limited to this (by the DNS naming spec).
If release name contains chart name it will be used as a full name.
*/}}
{{- define "swachhzero.fullname" -}}
{{- if .Values.global.fullnameOverride }}
{{- .Values.global.fullnameOverride | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- $name := default .Chart.Name .Values.global.nameOverride }}
{{- if contains $name .Release.Name }}
{{- .Release.Name | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- printf "%s-%s" .Release.Name $name | trunc 63 | trimSuffix "-" }}
{{- end }}
{{- end }}
{{- end }}

{{/*
Create chart name and version as used by the chart label.
*/}}
{{- define "swachhzero.chart" -}}
{{- printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/*
Common labels
*/}}
{{- define "swachhzero.labels" -}}
helm.sh/chart: {{ include "swachhzero.chart" . }}
{{ include "swachhzero.selectorLabels" . }}
{{- if .Chart.AppVersion }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
{{- end }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end }}

{{/*
Selector labels
*/}}
{{- define "swachhzero.selectorLabels" -}}
app.kubernetes.io/name: {{ include "swachhzero.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end }}

{{/*
Create the name of the service account to use
*/}}
{{- define "swachhzero.serviceAccountName" -}}
{{- if .Values.serviceAccount.create }}
{{- default (include "swachhzero.fullname" .) .Values.serviceAccount.name }}
{{- else }}
{{- default "default" .Values.serviceAccount.name }}
{{- end }}
{{- end }}

{{/*
API component labels
*/}}
{{- define "swachhzero.api.labels" -}}
{{ include "swachhzero.labels" . }}
app.kubernetes.io/component: api
{{- end }}

{{/*
API component selector labels
*/}}
{{- define "swachhzero.api.selectorLabels" -}}
{{ include "swachhzero.selectorLabels" . }}
app.kubernetes.io/component: api
{{- end }}

{{/*
Frontend component labels
*/}}
{{- define "swachhzero.frontend.labels" -}}
{{ include "swachhzero.labels" . }}
app.kubernetes.io/component: frontend
{{- end }}

{{/*
Frontend component selector labels
*/}}
{{- define "swachhzero.frontend.selectorLabels" -}}
{{ include "swachhzero.selectorLabels" . }}
app.kubernetes.io/component: frontend
{{- end }}

{{/*
Worker component labels
*/}}
{{- define "swachhzero.worker.labels" -}}
{{ include "swachhzero.labels" . }}
app.kubernetes.io/component: worker
{{- end }}

{{/*
Worker component selector labels
*/}}
{{- define "swachhzero.worker.selectorLabels" -}}
{{ include "swachhzero.selectorLabels" . }}
app.kubernetes.io/component: worker
{{- end }}

{{/*
Return the proper image name
*/}}
{{- define "swachhzero.image" -}}
{{- $registryName := .Values.global.imageRegistry | default "" -}}
{{- $repositoryName := .repository -}}
{{- $tag := .tag | toString -}}
{{- if $registryName }}
{{- printf "%s/%s:%s" $registryName $repositoryName $tag -}}
{{- else }}
{{- printf "%s:%s" $repositoryName $tag -}}
{{- end }}
{{- end }}