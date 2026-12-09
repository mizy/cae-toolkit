// Registry of 3D workbench cases. Everything case-specific (title, status, sample, default view)
// lives here; mountWorkbench and case-chrome.js read it instead of branching on case ids.
// status: validated | diagnostic | failed | demo. Set it from measured evidence only.
export const STATUS={validated:'已验证',diagnostic:'诊断中',failed:'未通过',demo:'演示'};

const AHMED={
  family:'ahmed',group:'汽车外流',
  subtitle:'40 m/s · 车底、斜背与近尾迹局部加密 · 标准 Ahmed 车体',
  validation:'',fixedResolution:'局部加密 · 96 × 40 × 64',
  inlet:{min:20,max:50,step:1},view:{axis:2,quantity:'speed'}
};

const WINDSOR={
  group:'汽车外流',kind:'static',status:'failed',
  subtitle:'39.67 m/s · 96 × 40 × 64 粗网格 · 零偏航无轮 · 窗口平均场（只读）',
  fixedResolution:'96 × 40 × 64',view:{axis:2,quantity:'speed'},
  windows:[0,1],focus:{point:[5.2,.2,.96],height:.9}
};

export const CASES=[
  {...AHMED,id:'ahmed',label:'Ahmed 体 · 25°',title:'Ahmed 体 · 25° 尾斜面',sample:'ahmed-25',
    status:'diagnostic',statusNote:'尾后三截面速度已对照风洞实测；同装置阻力系数尚未验证'},
  {...AHMED,id:'ahmed-les',label:'Ahmed 体 · Smagorinsky LES',title:'Ahmed 体 · Smagorinsky LES',sample:'ahmed-les',
    status:'diagnostic',statusNote:'尾流速度误差大于体素边界对照；阻力系数尚未验证'},
  {...AHMED,id:'wind-tunnel',label:'数值风洞 · Ahmed 25°',title:'数值风洞 · Ahmed 25°',sample:'ahmed-25',
    status:'demo',statusNote:'比较试验段壁面条件的演示，未对照实验'},
  {...WINDSOR,id:'windsor-nosgs',label:'Windsor 无轮 · 无 SGS',title:'Windsor 无轮 · 无 SGS',sample:'windsor-nosgs',
    statusNote:'回流位置与远尾迹速度亏损未过暂定门限 0.10；数值引自验收记录，非本页新测',
    validation:'对照 Windsor 公开 PIV：x=0.917 m 截面实测回流约 6.1%，本场两窗 14.0% / 10.2%，回流区重叠 IoU 0.44 / 0.57，远尾迹流向速度 RMSE/U∞ 约 0.17–0.19，均未通过。此处是窗口平均场，不含瞬时涡结构。'},
  {...WINDSOR,id:'windsor-sst',label:'Windsor 无轮 · SST',title:'Windsor 无轮 · SST k-ω',sample:'windsor-sst',
    statusNote:'回流面积接近但位置不对；数值引自验收记录，非本页新测',
    validation:'与无 SGS 同一求解器版本，仅湍流模型不同。x=0.917 m 回流约 8.1% / 6.7%（实测约 6.1%），窗1 回流面积 0.0093 m²（实测 0.00844），但 IoU 仅 0.44，流向速度 RMSE/U∞ 约 0.17，未通过。面积接近不代表位置正确。'},
  {id:'tapered',group:'基础外流',label:'有限展向锥形体',title:'锥形体绕流',
    subtitle:'有限展向实体 · 三维不可压缩流 · 规则体网格',sample:null,
    status:'demo',statusNote:'功能演示，无实验对照'},
  {id:'cylinder',group:'基础外流',label:'圆柱涡街 · Re 100',title:'圆柱绕流',
    subtitle:'贯穿周期展向的圆柱 · Re 100 · 非稳态脱涡',sample:null,
    validation:'5 mm 网格的两个尾迹探针记录到交替横流，3–6 s 内测得脱涡周期约 0.396 s。此处涡量按正负着色。',
    view:{axis:2,quantity:'curl'},
    status:'diagnostic',statusNote:'脱涡周期来自探针记录；本页未载入文献对照'}
];

export const caseById=id=>CASES.find(c=>c.id===id);
