---
department: engineering
visibility: department
allowed_roles: 
---
# Engineering Architecture

The payments service uses a Postgres primary with read replicas and publishes events to Kafka. Deployments run through GitHub Actions with canary releases at 5 percent traffic for 30 minutes. Every service exposes health and metrics endpoints.
