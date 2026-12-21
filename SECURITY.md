<!-- parts taken from NumPy's and SciPy's Security Policies and https://github.com/github/form-templates/blob/main/SECURITY.md -->

# Security

Tolomeo's maintainers are not security experts. However, we are conscientious about security and experts in both the Tolomeo codebase and how it's used.

## Reporting Security Issues

If you believe you have found a security vulnerability, report it to us through [GitHub Private Vulnerability Reporting](https://github.com/giusesorrentino/tolomeo/security/advisories/new).

**Do not report security vulnerabilities through public GitHub issues, discussions, or pull requests.**

Please include as much of the information listed below as you can to help us better understand and resolve the issue:

- The type of issue
- Full paths of source file(s) related to the manifestation of the issue
- The location of the affected source code (tag/branch/commit or direct URL)
- Any special configuration required to reproduce the issue
- Step-by-step instructions to reproduce the issue
- Proof-of-concept or exploit code (if possible)
- Impact of the issue, including how an attacker might exploit the issue

This information will help us triage your report more quickly, and will be reviewed as soon as reasonably possible.

## Security Updates

Security issues in third-party dependencies are generally addressed by updating the affected dependency when a security fix is available. Only the latest release receives security fixes; older releases may get a backport when one is practical.

## Scope

Tolomeo is not designed to be exposed directly to untrusted users. A user who can freely execute Tolomeo (or Python) functions must be considered to have the same privileges as the process/Python interpreter.

If one can already execute Python code, there are far worse things one can do than use all available CPU cycles. Therefore, while such issues may be bugs, they are not security issues. Tolomeo is pure Python: a crash inside NumPy, SciPy or Astropy should be reported to that project.

Before reporting a security issue, please consider and describe the attack vector in detail—and in particular whether that attack vector assumes being able to freely execute Tolomeo functions.

Tolomeo reads YAML files with `yaml.safe_load`, FITS files with Astropy and text tables with NumPy, and never unpickles or executes data. When working with non-trivial untrusted data, it is advisable to sandbox the analysis to guard against potential privilege escalation.
