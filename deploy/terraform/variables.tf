/**
 * SwachhZero Infrastructure Configuration
 * Variables for Terraform deployment
 */

# Project configuration
variable "project_id" {
  description = "The GCP project ID"
  type        = string
}

variable "project_prefix" {
  description = "Prefix for resource names"
  type        = string
  default     = "swachhzero"
}

# Region and zone configuration
variable "region" {
  description = "The GCP region for resources"
  type        = string
  default     = "us-central1"
}

variable "zone" {
  description = "The GCP zone for zonal resources (leave empty for regional)"
  type        = string
  default     = ""
}

# Network configuration
variable "subnet_cidr" {
  description = "CIDR range for the subnet"
  type        = string
  default     = "10.0.0.0/20"
}

variable "pods_cidr" {
  description = "CIDR range for Kubernetes pods"
  type        = string
  default     = "10.16.0.0/14"
}

variable "services_cidr" {
  description = "CIDR range for Kubernetes services"
  type        = string
  default     = "10.20.0.0/20"
}

variable "master_cidr" {
  description = "CIDR range for the GKE master (required for private clusters)"
  type        = string
  default     = "172.16.0.0/28"
}

# GKE cluster configuration
variable "regional_cluster" {
  description = "Whether to create a regional GKE cluster"
  type        = bool
  default     = true
}

variable "private_cluster" {
  description = "Whether to create a private GKE cluster"
  type        = bool
  default     = true
}

variable "preemptible_nodes" {
  description = "Whether to use preemptible nodes for the GKE cluster"
  type        = bool
  default     = false
}

# General node pool configuration
variable "general_node_count" {
  description = "Number of nodes in the general node pool"
  type        = number
  default     = 3
}

variable "general_machine_type" {
  description = "Machine type for the general node pool"
  type        = string
  default     = "e2-standard-4"
}

variable "general_disk_size_gb" {
  description = "Disk size in GB for the general node pool"
  type        = number
  default     = 100
}

# GPU node pool configuration
variable "enable_gpu_nodes" {
  description = "Whether to create a GPU node pool"
  type        = bool
  default     = false
}

variable "gpu_node_count" {
  description = "Number of nodes in the GPU node pool"
  type        = number
  default     = 1
}

variable "gpu_machine_type" {
  description = "Machine type for the GPU node pool"
  type        = string
  default     = "n1-standard-8"
}

variable "gpu_disk_size_gb" {
  description = "Disk size in GB for the GPU node pool"
  type        = number
  default     = 200
}

variable "gpu_type" {
  description = "Type of GPU to attach to the GPU node pool"
  type        = string
  default     = "nvidia-tesla-t4"
}

variable "gpu_count" {
  description = "Number of GPUs per node in the GPU node pool"
  type        = number
  default     = 1
}

# Cloud SQL configuration
variable "db_instance_tier" {
  description = "The machine type for the Cloud SQL instance"
  type        = string
  default     = "db-custom-4-15360"  # 4 vCPUs, 15GB RAM
}

variable "high_availability" {
  description = "Whether to enable high availability for Cloud SQL"
  type        = bool
  default     = true
}

variable "private_network_db" {
  description = "Whether to use a private network for Cloud SQL"
  type        = bool
  default     = true
}

variable "db_authorized_networks" {
  description = "Map of authorized networks for Cloud SQL instance"
  type        = map(string)
  default     = {}
}

variable "db_disk_size_gb" {
  description = "Disk size in GB for Cloud SQL"
  type        = number
  default     = 100
}

variable "db_name" {
  description = "The name of the database to create"
  type        = string
  default     = "swachhzero"
}

variable "db_user" {
  description = "The username for the database"
  type        = string
  default     = "swachhzero"
}

variable "db_password" {
  description = "The password for the database user"
  type        = string
  sensitive   = true
}

# Redis configuration
variable "redis_memory_size_gb" {
  description = "Memory size in GB for Redis instance"
  type        = number
  default     = 5
}

variable "redis_ip_range" {
  description = "IP range for the Redis instance"
  type        = string
  default     = "10.30.0.0/29"
}

# General configuration
variable "deletion_protection" {
  description = "Whether to enable deletion protection for resources"
  type        = bool
  default     = true
}