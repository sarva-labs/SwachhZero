/**
 * SwachhZero Infrastructure Configuration
 * Terraform outputs
 */

# GKE cluster outputs
output "kubernetes_cluster_name" {
  description = "GKE cluster name"
  value       = google_container_cluster.primary.name
}

output "kubernetes_cluster_host" {
  description = "GKE cluster host"
  value       = "https://${google_container_cluster.primary.endpoint}"
  sensitive   = true
}

output "kubernetes_cluster_location" {
  description = "GKE cluster location"
  value       = google_container_cluster.primary.location
}

output "kubernetes_cluster_ca_certificate" {
  description = "GKE cluster CA certificate"
  value       = base64decode(google_container_cluster.primary.master_auth[0].cluster_ca_certificate)
  sensitive   = true
}

# Database outputs
output "database_instance_name" {
  description = "Cloud SQL instance name"
  value       = google_sql_database_instance.postgres.name
}

output "database_connection_name" {
  description = "Cloud SQL connection name"
  value       = google_sql_database_instance.postgres.connection_name
}

output "database_public_ip" {
  description = "Cloud SQL public IP address"
  value       = google_sql_database_instance.postgres.public_ip_address
  sensitive   = true
}

output "database_private_ip" {
  description = "Cloud SQL private IP address"
  value       = google_sql_database_instance.postgres.private_ip_address
  sensitive   = true
}

output "database_name" {
  description = "Database name"
  value       = google_sql_database.database.name
}

output "database_user" {
  description = "Database user"
  value       = google_sql_user.user.name
}

# Redis outputs
output "redis_instance_name" {
  description = "Redis instance name"
  value       = google_redis_instance.redis.name
}

output "redis_host" {
  description = "Redis host"
  value       = google_redis_instance.redis.host
}

output "redis_port" {
  description = "Redis port"
  value       = google_redis_instance.redis.port
}

# Storage outputs
output "storage_bucket_name" {
  description = "Main storage bucket name"
  value       = google_storage_bucket.storage.name
}

output "mlflow_bucket_name" {
  description = "MLflow artifacts bucket name"
  value       = google_storage_bucket.mlflow.name
}

output "datalake_bucket_name" {
  description = "Data lake bucket name"
  value       = google_storage_bucket.datalake.name
}

# Network outputs
output "vpc_network_name" {
  description = "VPC network name"
  value       = google_compute_network.vpc_network.name
}

output "subnet_name" {
  description = "Subnet name"
  value       = google_compute_subnetwork.subnet.name
}

# Service account outputs
output "service_account_email" {
  description = "GKE service account email"
  value       = google_service_account.gke_service_account.email
}