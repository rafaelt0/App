from verify import drive
import json
s=json.loads(drive('eval','''(() => {
const item=document.querySelector(".hm-block:focus") ?? document.querySelector(".hm-block:hover");
return {readout:document.querySelector(".hm-readout")?.innerText, label:item?.ariaLabel}})()'''))
print(s)
assert s.get("label") and s["readout"] in s["label"]
