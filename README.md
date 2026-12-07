# IoT-anomaly-detection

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

