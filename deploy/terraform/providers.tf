/**
 * SwachhZero Infrastructure Configuration
 * Terraform provider configuration
 */

terraform {
  required_version = ">= 1.0.0"
  
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 4.80.0"
    }
    google-beta = {
      source  = "hashicorp/google-beta"
      version = "~> 4.80.0"
    }
    kubernetes = {
      source  = "hashicorp/kubernetes"
      version = "~> 2.23.0"
    }
    helm = {
      source  = "hashicorp/helm"
      version = "~> 2.11.0"
    }
    random = {
      source  = "hashicorp/random"
      version = "~> 3.5.1"
    }
  }
  
  # Uncomment this block to use Terraform Cloud for state management
  # backend "gcs" {
  #   bucket = "swachhzero-terraform-state"
  #   prefix = "terraform/state"
  # }
}

# Configure Kubernetes provider with GKE cluster credentials
# This will be used if you want to deploy resources to the cluster using Terraform
provider "kubernetes" {
  host                   = "https://${google_container_cluster.primary.endpoint}"
  token                  = data.google_client_config.default.access_token
  cluster_ca_certificate = base64decode(google_container_cluster.primary.master_auth[0].cluster_ca_certificate)
}

# Configure Helm provider with GKE cluster credentials
# This will be used if you want to deploy Helm charts to the cluster using Terraform
provider "helm" {
  kubernetes {
    host                   = "https://${google_container_cluster.primary.endpoint}"
    token                  = data.google_client_config.default.access_token
    cluster_ca_certificate = base64decode(google_container_cluster.primary.master_auth[0].cluster_ca_certificate)
  }
}

# Get Google client configuration for authentication
data "google_client_config" "default" {}