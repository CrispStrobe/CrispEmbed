| recipe | MiB | final cos min (case) | per case | top1 agree min | free-run IDs exact | text = F16 (boxes stripped) | max box delta | wall s |
|---|---|---|---|---|---|---|---|---|
| f16 | - | - |  | - | 4/4 | 4/4 | 0 | 1290 |
| f16cuda | - | 0.9789 (german) | paragraphs:0.9989 table:0.9941 receipt:0.9989 german:0.9789 | 1.0000 | 0/- | - | - | 66 |
| q4kns | 2188.6 | 0.9291 (german) | paragraphs:0.9616 table:0.9582 receipt:0.9617 german:0.9291 | 0.9805 | 0/- | - | - | 55 |
| q4kns_clip16 | 2458.6 | 0.9282 (german) | paragraphs:0.9470 table:0.9658 receipt:0.9632 german:0.9282 | 0.9818 | 0/- | - | - | 57 |
| q4kns_sam16 | 2264.6 | 0.9265 (german) | paragraphs:0.9663 table:0.9496 receipt:0.9697 german:0.9265 | 0.9818 | 0/- | - | - | 55 |
| q4kns_vall16 | 2540.6 | 0.9467 (table) | paragraphs:0.9668 table:0.9467 receipt:0.9724 german:0.9675 | 0.9818 | 0/4 | 4/4 | 2 | 119 |
| q4kns_vallproj16 | 2543.0 | 0.9266 (german) | paragraphs:0.9690 table:0.9739 receipt:0.9664 german:0.9266 | 0.9758 | 0/- | - | - | 60 |
| q4kns_vboth16 | 2534.6 | 0.9254 (german) | paragraphs:0.9682 table:0.9480 receipt:0.9672 german:0.9254 | 0.9758 | 0/4 | 4/4 | 3 | 115 |
| q8_vboth16 | 3743.4 | 0.9723 (receipt) | paragraphs:0.9748 table:0.9851 receipt:0.9723 german:0.9951 | 0.9879 | 0/- | - | - | 63 |
| q8sh16_vall16 | 3817.1 | 0.9766 (receipt) | paragraphs:0.9922 table:0.9849 receipt:0.9766 german:0.9944 | 0.9928 | 1/4 | 4/4 | 3 | 125 |
| q8sh16_vboth16 | 3811.0 | 0.9723 (receipt) | paragraphs:0.9915 table:0.9837 receipt:0.9723 german:0.9938 | 0.9856 | 0/4 | 4/4 | 3 | 128 |
