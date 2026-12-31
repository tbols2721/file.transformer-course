#!/usr/bin/env python3
"""Reproduce Chapter 27b arithmetic on CPU; link rates are model assumptions."""
import ipaddress

def main():
    network=ipaddress.ip_interface('192.0.2.11/24').network
    print(f'network={network} mask={network.netmask} broadcast={network.broadcast_address}')
    print(f'host bits={32-network.prefixlen} addresses={network.num_addresses} traditional usable={network.num_addresses-2}')
    print(f'152 in binary={152:08b}; mask octet 255={255:08b}; 152 & 0={152 & 0}')
    print('Private ranges:')
    for prefix in ('10.0.0.0/8','172.16.0.0/12','192.168.0.0/16'):
        n=ipaddress.ip_network(prefix); print(f'{n}: {n.network_address} through {n.broadcast_address}')
    print('Illustrative serial request latency (not measured):')
    for rtt in (.3,40): print(f'RTT={rtt:g} ms: 1000 serial waits={1000*rtt/1000:g} s')
    print('N=2 ring, decimal MB and ideal milliseconds, no protocol overhead:')
    print('params dtype MB 1GbE_ms 10GbE_ms 200Gb_ms NVLink450GBs_ms')
    for params in (10_000_000,100_000_000,60_000_000):
        for dtype,width in (('fp32',4),('bf16',2)):
            size=params*width
            times=[size/rate*1000 for rate in (1e9/8,10e9/8,200e9/8,450e9)]
            print(f'{params//1_000_000}M {dtype} {size/1e6:.0f} '+' '.join(f'{x:.3f}' for x in times))
    print('N=8 multiplier:', 2*(8-1)/8)
    print('One GB ideal time on current 1Gb/s link:', 1e9/(1e9/8),'s')
    print('743 MiB in decimal MB:',743*2**20/1e6)
    print('DataLoader shared-memory example MiB:',4*2*64*3*224*224*4/2**20)

if __name__=='__main__': main()
