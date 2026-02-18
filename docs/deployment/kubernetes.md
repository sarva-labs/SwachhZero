# Kubernetes Deployment Guide

Deploy SwachhZero at production scale using Helm charts on Kubernetes, with optional Terraform for cloud infrastructure provisioning.

**Source:** [`deploy/helm/swachhzero/`](../../deploy/helm/swachhzero/) · [`deploy/terraform/`](../../deploy/terraform/)

---

## Prerequisites

| Tool | Version | Purpose |
|------|---------|---------|
| kubectl | 1.28+ | Kubernetes CLI |
| Helm | 3.14+ | Package manager |
| Terraform | 1.7+ | Infrastructure provisioning (optional) |

Verify:

```bash
kubectl version --client
helm version
terraform version  # optional
```

---

## Architecture

```mermaid
graph TB
    subgraph Kubernetes Cluster
        subgraph Namespace: swachhzero
            ING[Ingress<br/>TLS Termination] --> API[API Deployment<br/>3 replicas]
            ING --> FE[Frontend Deployment<br/>2 replicas]
            API --> WK[Worker Deployment<br/>2–8 replicas]
            API --> PG[(PostgreSQL<br/>StatefulSet)]
            API --> TS[(TimescaleDB<br/>StatefulSet)]
            API --> RD[(Redis<br/>StatefulSet)]
            API --> N4J[(Neo4j<br/>StatefulSet)]
            WK --> MN[(MinIO<br/>StatefulSet)]
            WK --> KF[(Kafka<br/>StatefulSet)]
        end

        HPA[HPA<br/>Auto-scaling] --> API & WK
        PDB[PodDisruptionBudget] --> API & FE

        subgraph Monitoring
            PR[Prometheus] --> API & WK
            GR[Grafana] --> PR
        end
    end

    subgraph GPU Node Pool
        GPU[GPU Nodes<br/>NVIDIA A100] --> WK
    end
```

---

## Helm Chart Installation

### 1. Add the Repository (if published)

```bash
helm repo add swachhzero https://charts.swachhzero.earth
helm repo update
```

### 2. Install from Local Chart

```bash
# Create namespace
kubectl create namespace swachhzero

# Install with default values
helm install swachhzero deploy/helm/swachhzero \
  --namespace swachhzero \
  --wait

# Or install with custom values
helm install swachhzero deploy/helm/swachhzero \
  --namespace swachhzero \
  --values my-values.yaml \
  --wait
```

### 3. Verify Deployment

```bash
kubectl get pods -n swachhzero
kubectl get services -n swachhzero

# Check API health
kubectl port-forward svc/swachhzero-api 8000:8000 -n swachhzero
curl http://localhost:8000/api/health
```

---

## Configuration via values.yaml

The Helm chart is configured through [`values.yaml`](../../deploy/helm/swachhzero/values.yaml). Key sections:

### API Configuration

```yaml
api:
  replicaCount: 3
  image:
    repository: swachhzero/api
    tag: "latest"
    pullPolicy: IfNotPresent
  resources:
    requests:
      cpu: 500m
      memory: 1Gi
    limits:
      cpu: 2000m
      memory: 4Gi
  env:
    SZ_ENVIRONMENT: production
    SZ_LOG_LEVEL: WARNING
    SZ_API_WORKERS: "4"
    SZ_API_RATE_LIMIT_PER_MINUTE: "600"
  service:
    type: ClusterIP
    port: 8000
```

### Frontend Configuration

```yaml
frontend:
  replicaCount: 2
  image:
    repository: swachhzero/frontend
    tag: "latest"
  resources:
    requests:
      cpu: 200m
      memory: 256Mi
    limits:
      cpu: 1000m
      memory: 1Gi
  env:
    NEXT_PUBLIC_API_URL: "https://api.swachhzero.earth"
```

### Worker Configuration

```yaml
worker:
  replicaCount: 2
  image:
    repository: swachhzero/worker
    tag: "latest"
  resources:
    requests:
      cpu: 1000m
      memory: 2Gi
    limits:
      cpu: 4000m
      memory: 8Gi
  env:
    SZ_ML_DEVICE: "auto"
    SZ_ML_DEFAULT_BATCH_SIZE: "64"
```

### Secrets

```yaml
secrets:
  postgresPassword: ""       # Set via --set or external secret manager
  timescaledbPassword: ""
  redisPassword: ""
  neo4jPassword: ""
  minioSecretKey: ""
  secretKey: ""              # SZ_SECURITY_SECRET_KEY
  jwtPrivateKey: ""
```

**Recommended:** Use an external secret manager (Vault, AWS Secrets Manager, or Kubernetes External Secrets) instead of embedding secrets in values.

```bash
# Set secrets during installation
helm install swachhzero deploy/helm/swachhzero \
  --namespace swachhzero \
  --set secrets.postgresPassword="$(openssl rand -base64 32)" \
  --set secrets.secretKey="$(python -c 'import secrets; print(secrets.token_urlsafe(64))')"
```

---

## Scaling and Autoscaling

### Horizontal Pod Autoscaler (HPA)

The chart includes HPA for the API and worker deployments:

```yaml
autoscaling:
  api:
    enabled: true
    minReplicas: 3
    maxReplicas: 10
    targetCPUUtilisation: 70
    targetMemoryUtilisation: 80
  worker:
    enabled: true
    minReplicas: 2
    maxReplicas: 8
    targetCPUUtilisation: 80
```

### Manual Scaling

```bash
# Scale API replicas
kubectl scale deployment swachhzero-api --replicas=5 -n swachhzero

# Scale workers
kubectl scale deployment swachhzero-worker --replicas=4 -n swachhzero
```

### Vertical Pod Autoscaler (VPA)

For automatic resource right-sizing, install the VPA and annotate deployments:

```bash
kubectl annotate deployment swachhzero-api \
  vpa-recommender.kubernetes.io/enabled="true" \
  -n swachhzero
```

---

## GPU Node Pools

### Node Labels

Label GPU nodes for targeted scheduling:

```bash
kubectl label nodes gpu-node-1 accelerator=nvidia-a100
kubectl label nodes gpu-node-1 swachhzero.earth/gpu=true
```

### Worker GPU Scheduling

```yaml
worker:
  nodeSelector:
    swachhzero.earth/gpu: "true"
  tolerations:
    - key: nvidia.com/gpu
      operator: Exists
      effect: NoSchedule
  resources:
    limits:
      nvidia.com/gpu: 1
  env:
    SZ_ML_DEVICE: "cuda"
    SZ_ML_MIXED_PRECISION: "true"
```

### Cloud Provider GPU Node Pools

**GKE:**
```bash
gcloud container node-pools create gpu-pool \
  --cluster swachhzero \
  --machine-type n1-standard-8 \
  --accelerator type=nvidia-tesla-a100,count=1 \
  --num-nodes 2
```

**EKS:**
```bash
eksctl create nodegroup \
  --cluster swachhzero \
  --node-type p3.2xlarge \
  --nodes 2 \
  --name gpu-workers
```

---

## Monitoring Stack

### Prometheus

The chart deploys a Prometheus instance configured to scrape SwachhZero metrics:

```yaml
monitoring:
  prometheus:
    enabled: true
    retention: 30d
    storage: 50Gi
  grafana:
    enabled: true
    adminPassword: ""  # set via secrets
    dashboards:
      - swachhzero-overview
      - swachhzero-api-metrics
      - swachhzero-ml-training
```

Access Grafana:

```bash
kubectl port-forward svc/swachhzero-grafana 3001:3000 -n swachhzero
# Open http://localhost:3001
```

### Alerts

Pre-configured Prometheus alert rules:

| Alert | Condition | Severity |
|-------|-----------|----------|
| APIHighLatency | p99 > 5s for 5m | warning |
| APIErrorRate | 5xx > 1% for 5m | critical |
| WorkerQueueDepth | > 1000 tasks for 10m | warning |
| DiskSpaceLow | < 10% free | critical |
| GPUMemoryHigh | > 90% for 10m | warning |

---

## TLS / Ingress Setup

### With NGINX Ingress Controller

```yaml
ingress:
  enabled: true
  className: nginx
  annotations:
    cert-manager.io/cluster-issuer: letsencrypt-prod
    nginx.ingress.kubernetes.io/rate-limit: "100"
    nginx.ingress.kubernetes.io/proxy-body-size: "100m"
  hosts:
    - host: api.swachhzero.earth
      paths:
        - path: /
          service: api
          port: 8000
    - host: dashboard.swachhzero.earth
      paths:
        - path: /
          service: frontend
          port: 3000
  tls:
    - secretName: swachhzero-tls
      hosts:
        - api.swachhzero.earth
        - dashboard.swachhzero.earth
```

### cert-manager for Automatic TLS

```bash
# Install cert-manager
kubectl apply -f https://github.com/cert-manager/cert-manager/releases/download/v1.14.0/cert-manager.yaml

# Create ClusterIssuer
kubectl apply -f - <<EOF
apiVersion: cert-manager.io/v1
kind: ClusterIssuer
metadata:
  name: letsencrypt-prod
spec:
  acme:
    server: https://acme-v02.api.letsencrypt.org/directory
    email: admin@swachhzero.earth
    privateKeySecretRef:
      name: letsencrypt-prod
    solvers:
      - http01:
          ingress:
            class: nginx
EOF
```

---

## Terraform Infrastructure Provisioning

The [`deploy/terraform/`](../../deploy/terraform/) directory provides infrastructure-as-code for cloud providers.

### AWS (EKS)

```bash
cd deploy/terraform

# Initialise
terraform init

# Plan
terraform plan \
  -var="cluster_name=swachhzero" \
  -var="region=ap-south-1" \
  -var="node_instance_type=m6i.xlarge" \
  -var="node_count=3" \
  -var="gpu_node_count=2"

# Apply
terraform apply
```

Key resources provisioned:

- **EKS cluster** with managed node groups
- **RDS PostgreSQL** with PostGIS (multi-AZ)
- **ElastiCache Redis** cluster
- **S3 buckets** for data lake
- **MSK (Kafka)** cluster
- **VPC** with public/private subnets
- **IAM roles** and security groups

### Outputs

```bash
terraform output
# kubeconfig_path = "~/.kube/swachhzero"
# api_endpoint = "https://api.swachhzero.earth"
# database_endpoint = "swachhzero.xxx.ap-south-1.rds.amazonaws.com"
# s3_bucket_raw = "swachhzero-raw-ap-south-1"
```

---

## Upgrade and Rollback

```bash
# Upgrade to a new version
helm upgrade swachhzero deploy/helm/swachhzero \
  --namespace swachhzero \
  --set api.image.tag=v0.2.0 \
  --wait

# Check rollout status
kubectl rollout status deployment/swachhzero-api -n swachhzero

# Rollback to previous release
helm rollback swachhzero 1 --namespace swachhzero
```

---

## Related Documentation

- [Docker Deployment](docker.md) — single-server deployment
- [Configuration Reference](../getting-started/configuration.md) — all settings
- [Architecture Overview](../architecture/SYSTEM_ARCHITECTURE.md) — system design
