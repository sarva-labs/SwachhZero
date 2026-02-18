/**
 * SwachhZero Infrastructure Configuration
 * Google Cloud Platform (GCP) Resources
 */

# Configure the Google Cloud provider
provider "google" {
  project = var.project_id
  region  = var.region
}

# Configure the Google Cloud Beta provider for features in beta
provider "google-beta" {
  project = var.project_id
  region  = var.region
}

# Local variables
locals {
  network_name           = "${var.project_prefix}-network"
  subnet_name            = "${var.project_prefix}-subnet"
  cluster_name           = "${var.project_prefix}-gke"
  service_account_name   = "${var.project_prefix}-sa"
  database_instance_name = "${var.project_prefix}-db"
  redis_instance_name    = "${var.project_prefix}-redis"
  storage_bucket_name    = "${var.project_prefix}-storage"
  location_id            = var.zone == "" ? var.region : var.zone
}

# VPC Network
resource "google_compute_network" "vpc_network" {
  name                    = local.network_name
  auto_create_subnetworks = false
  description             = "VPC Network for SwachhZero"
}

# Subnet
resource "google_compute_subnetwork" "subnet" {
  name          = local.subnet_name
  ip_cidr_range = var.subnet_cidr
  region        = var.region
  network       = google_compute_network.vpc_network.id
  
  secondary_ip_range {
    range_name    = "${local.subnet_name}-pods"
    ip_cidr_range = var.pods_cidr
  }
  
  secondary_ip_range {
    range_name    = "${local.subnet_name}-services"
    ip_cidr_range = var.services_cidr
  }
  
  private_ip_google_access = true
}

# Firewall rule for internal communication
resource "google_compute_firewall" "internal" {
  name    = "${local.network_name}-allow-internal"
  network = google_compute_network.vpc_network.name
  
  allow {
    protocol = "tcp"
  }
  allow {
    protocol = "udp"
  }
  allow {
    protocol = "icmp"
  }
  
  source_ranges = [var.subnet_cidr, var.pods_cidr, var.services_cidr]
}

# Service Account for GKE
resource "google_service_account" "gke_service_account" {
  account_id   = local.service_account_name
  display_name = "SwachhZero GKE Service Account"
  description  = "Service account for SwachhZero GKE cluster"
}

# IAM roles for the service account
resource "google_project_iam_member" "gke_sa_roles" {
  for_each = toset([
    "roles/logging.logWriter",
    "roles/monitoring.metricWriter",
    "roles/monitoring.viewer",
    "roles/storage.objectViewer"
  ])
  
  project = var.project_id
  role    = each.value
  member  = "serviceAccount:${google_service_account.gke_service_account.email}"
}

# GKE Cluster
resource "google_container_cluster" "primary" {
  provider = google-beta
  
  name     = local.cluster_name
  location = var.regional_cluster ? var.region : var.zone
  
  # We can't create a cluster with no node pool defined, but we want to only use
  # separately managed node pools. So we create the smallest possible default
  # node pool and immediately delete it.
  remove_default_node_pool = true
  initial_node_count       = 1
  
  network    = google_compute_network.vpc_network.id
  subnetwork = google_compute_subnetwork.subnet.id
  
  ip_allocation_policy {
    cluster_secondary_range_name  = "${local.subnet_name}-pods"
    services_secondary_range_name = "${local.subnet_name}-services"
  }
  
  private_cluster_config {
    enable_private_nodes    = var.private_cluster
    enable_private_endpoint = false
    master_ipv4_cidr_block  = var.private_cluster ? var.master_cidr : null
  }
  
  release_channel {
    channel = "REGULAR"
  }
  
  workload_identity_config {
    workload_pool = "${var.project_id}.svc.id.goog"
  }
  
  addons_config {
    http_load_balancing {
      disabled = false
    }
    horizontal_pod_autoscaling {
      disabled = false
    }
    network_policy_config {
      disabled = false
    }
  }
  
  network_policy {
    enabled = true
  }
}

# General Node Pool
resource "google_container_node_pool" "general" {
  name       = "${local.cluster_name}-general"
  location   = var.regional_cluster ? var.region : var.zone
  cluster    = google_container_cluster.primary.name
  node_count = var.general_node_count
  
  node_config {
    preemptible  = var.preemptible_nodes
    machine_type = var.general_machine_type
    disk_size_gb = var.general_disk_size_gb
    disk_type    = "pd-standard"
    
    service_account = google_service_account.gke_service_account.email
    oauth_scopes = [
      "https://www.googleapis.com/auth/cloud-platform"
    ]
    
    workload_metadata_config {
      mode = "GKE_METADATA"
    }
    
    labels = {
      role = "general"
    }
    
    taint = []
  }
  
  management {
    auto_repair  = true
    auto_upgrade = true
  }
  
  upgrade_settings {
    max_surge       = 1
    max_unavailable = 0
  }
}

# GPU Node Pool (optional)
resource "google_container_node_pool" "gpu" {
  count = var.enable_gpu_nodes ? 1 : 0
  
  name       = "${local.cluster_name}-gpu"
  location   = var.regional_cluster ? var.region : var.zone
  cluster    = google_container_cluster.primary.name
  node_count = var.gpu_node_count
  
  node_config {
    preemptible  = var.preemptible_nodes
    machine_type = var.gpu_machine_type
    disk_size_gb = var.gpu_disk_size_gb
    disk_type    = "pd-ssd"
    
    guest_accelerator {
      type  = var.gpu_type
      count = var.gpu_count
    }
    
    service_account = google_service_account.gke_service_account.email
    oauth_scopes = [
      "https://www.googleapis.com/auth/cloud-platform"
    ]
    
    workload_metadata_config {
      mode = "GKE_METADATA"
    }
    
    labels = {
      role = "gpu"
    }
    
    taint {
      key    = "nvidia.com/gpu"
      value  = "present"
      effect = "NO_SCHEDULE"
    }
  }
  
  management {
    auto_repair  = true
    auto_upgrade = true
  }
  
  upgrade_settings {
    max_surge       = 1
    max_unavailable = 0
  }
}

# Cloud SQL PostgreSQL instance
resource "google_sql_database_instance" "postgres" {
  name             = local.database_instance_name
  database_version = "POSTGRES_16"
  region           = var.region
  
  settings {
    tier              = var.db_instance_tier
    availability_type = var.high_availability ? "REGIONAL" : "ZONAL"
    
    backup_configuration {
      enabled            = true
      start_time         = "02:00"
      binary_log_enabled = false
    }
    
    ip_configuration {
      ipv4_enabled    = !var.private_network_db
      private_network = var.private_network_db ? google_compute_network.vpc_network.id : null
      
      dynamic "authorized_networks" {
        for_each = var.db_authorized_networks
        content {
          name  = authorized_networks.key
          value = authorized_networks.value
        }
      }
    }
    
    disk_size = var.db_disk_size_gb
    disk_type = "PD_SSD"
    
    database_flags {
      name  = "max_connections"
      value = "100"
    }
    
    database_flags {
      name  = "shared_buffers"
      value = "256MB"
    }
    
    maintenance_window {
      day  = 7  # Sunday
      hour = 3  # 3 AM
    }
  }
  
  deletion_protection = var.deletion_protection
}

# PostgreSQL database
resource "google_sql_database" "database" {
  name     = var.db_name
  instance = google_sql_database_instance.postgres.name
}

# PostgreSQL user
resource "google_sql_user" "user" {
  name     = var.db_user
  instance = google_sql_database_instance.postgres.name
  password = var.db_password
}

# Redis instance
resource "google_redis_instance" "redis" {
  name           = local.redis_instance_name
  tier           = "STANDARD_HA"
  memory_size_gb = var.redis_memory_size_gb
  region         = var.region
  
  authorized_network = google_compute_network.vpc_network.id
  connect_mode       = "PRIVATE_SERVICE_ACCESS"
  
  redis_version     = "REDIS_7_0"
  display_name      = "SwachhZero Redis"
  reserved_ip_range = var.redis_ip_range
}

# Cloud Storage buckets
resource "google_storage_bucket" "storage" {
  name          = local.storage_bucket_name
  location      = var.region
  force_destroy = !var.deletion_protection
  
  uniform_bucket_level_access = true
  
  versioning {
    enabled = true
  }
  
  lifecycle_rule {
    condition {
      age = 30
    }
    action {
      type = "SetStorageClass"
      storage_class = "NEARLINE"
    }
  }
  
  lifecycle_rule {
    condition {
      age = 90
    }
    action {
      type = "SetStorageClass"
      storage_class = "COLDLINE"
    }
  }
}

# Cloud Storage bucket for MLflow artifacts
resource "google_storage_bucket" "mlflow" {
  name          = "${local.storage_bucket_name}-mlflow"
  location      = var.region
  force_destroy = !var.deletion_protection
  
  uniform_bucket_level_access = true
}

# Cloud Storage bucket for data lake
resource "google_storage_bucket" "datalake" {
  name          = "${local.storage_bucket_name}-datalake"
  location      = var.region
  force_destroy = !var.deletion_protection
  
  uniform_bucket_level_access = true
  
  lifecycle_rule {
    condition {
      age = 60
    }
    action {
      type = "SetStorageClass"
      storage_class = "NEARLINE"
    }
  }
  
  lifecycle_rule {
    condition {
      age = 180
    }
    action {
      type = "SetStorageClass"
      storage_class = "COLDLINE"
    }
  }
}