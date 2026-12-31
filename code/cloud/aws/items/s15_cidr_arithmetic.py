import ipaddress

# By hand: a /n block has 2 ** (32 - n) addresses (32 bits in IPv4).
for prefix in (16, 20, 24, 28):
    print(f"/{prefix}: 2 ** {32 - prefix:>2} = {2 ** (32 - prefix):>6} addresses")

vpc = ipaddress.ip_network("10.0.0.0/16")
print("VPC", vpc, "has", vpc.num_addresses, "addresses,",
      vpc.network_address, "to", vpc.broadcast_address)

# Carve the /16 into /24 subnets.
subnets = list(vpc.subnets(new_prefix=24))
print("number of /24 subnets:", len(subnets))
print("first three:", [str(s) for s in subnets[:3]])

# AWS keeps 5 addresses in every subnet: the first four and the last one.
public = subnets[1]                       # 10.0.1.0/24
reserved = list(public)[:4] + [public.broadcast_address]
print("reserved in", public, ":", [str(a) for a in reserved])
print("usable by your machines:", public.num_addresses - 5)

# Is an address inside a block?  Do two blocks overlap?
print(ipaddress.ip_address("10.0.1.37") in public)
print(ipaddress.ip_network("10.0.1.0/24").overlaps(ipaddress.ip_network("10.0.0.0/23")))
print(ipaddress.ip_network("10.0.2.0/24").overlaps(ipaddress.ip_network("10.0.1.0/24")))

# A mistake: host bits set in a network address.
try:
    ipaddress.ip_network("10.0.1.5/24")
except ValueError as err:
    print("ValueError:", err)
