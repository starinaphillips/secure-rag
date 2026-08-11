import truststore

# Use the OS certificate store instead of the bundled certifi list, so TLS
# verification succeeds on networks with a corporate/AV SSL-inspecting proxy
# whose root CA is trusted by Windows but not by certifi.
truststore.inject_into_ssl()
