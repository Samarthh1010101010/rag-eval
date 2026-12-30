# Deploying

## Free, always: Render

Render > New > Blueprint > pick this repo, and paste a Gemini API key when asked.
The generated reviewer password is under the service's Environment tab.
It sleeps after 15 idle minutes and takes about a minute to wake. There is no disk,
so the audit log restarts empty each time. Guest limits rely on the forwarded address,
which a determined visitor can fake here; the daily limit still holds.

# AWS

`aws.yaml` creates one EC2 instance, a fixed address, a firewall that only allows
web traffic, and a role that can read a single secret. Caddy obtains the HTTPS
certificate for `<address>.sslip.io`, so no domain is needed.

On the AWS **Free plan** this runs on sign-up credits and cannot be billed: the account
closes after 6 months or when the credits run out. On a Paid plan, or an older
account, the instance, disk and public address cost money, so set a budget alert first.

## Start

1. In the AWS console choose the Mumbai region (`ap-south-1`).
2. For real answers: Systems Manager > Parameter Store > Create parameter. Name
   `/rag-eval/gemini-api-key`, type **SecureString**, value your key. Skip this for demo mode.
3. CloudFormation > Create stack > Upload a template file > `aws.yaml`. Pick `demo` or
   `gemini`, accept the IAM notice and create it.
4. When it says CREATE_COMPLETE, open the `Url` output. The certificate can take
   a few minutes the first time.

## Make a reviewer account

EC2 > the `rag-eval` instance > Connect > Session Manager:

```bash
sudo docker exec -it app python -m app.users YOURNAME --role reviewer
```

## Update

In the same Session Manager window:

```bash
sudo git -C /opt/rag-eval pull && sudo /opt/rag-eval/deploy/up.sh
```

Accounts and the audit log are in a Docker volume and survive this. They do **not**
survive deleting the stack, or a stack update that replaces the instance (a changed
AMI or first-boot script does that).

## Stop paying

Delete the stack in CloudFormation. This removes everything it created.

## If the stack fails

Set "Preserve successfully provisioned resources" when creating it, then read
`/var/log/cloud-init-output.log` through Session Manager.

## Why it is built this way

- **One instance, not ECS with a load balancer:** SQLite and an in-memory index need
  exactly one process. A load balancer would add cost without adding capacity.
- **No SSH:** Session Manager needs no open port and no key file.
- **Key in Parameter Store:** it never appears in the template, the repo or the image.
- **Daily limit across all users:** per-user limits alone do not cap model spend.
