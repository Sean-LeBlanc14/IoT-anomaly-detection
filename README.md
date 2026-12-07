# IoT-anomaly-detection

## Project Objectives
**Problem:** Infected IoT devices are hard to protect, but a router sees all their traffic. A router is small, so the detector has to be cheap.

**Baseline:** Five model types all catch about 99.9% of attacks, except isolation forest. Accuracy alone can't pick a winner, so cost has to.

**Shrinking models:** How small can each model get before performance drops?

**Fewer features:** How much can we cut the traffic stats the router must calculate?

**Real hardware:** Evaluate speed and size of the smallest accurate models on a router-class device.

**Stress tests:** What can still go wrong, even with a small accurate model? Poisoned training data and slow attacks.

## Commands to Connect Pi Wirelessly to Internet
```
uci set network.wwan=interface
uci set network.wwan.proto='dhcp'
uci commit network

uci add_list firewall.@zone[1].network='wwan'
uci commit firewall

uci add wireless wifi-iface
uci set wireless.@wifi-iface[-1].device='radio0'
uci set wireless.@wifi-iface[-1].network='wwan'
uci set wireless.@wifi-iface[-1].mode='sta'
uci set wireless.@wifi-iface[-1].ssid='UPSTREAM_WIFI_SSID'
uci set wireless.@wifi-iface[-1].encryption='psk2'
uci set wireless.@wifi-iface[-1].key='UPSTREAM_WIFI_PASSWORD'
uci set wireless.@wifi-iface[-1].disabled='0'
uci commit wireless
/etc/init.d/network reload
wifi reload
```

