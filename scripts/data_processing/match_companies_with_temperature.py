#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
建立企业与气温数据的地址匹配关系
"""
import pandas as pd
import re
from pathlib import Path
from collections import defaultdict

project_root = Path(__file__).resolve().parent.parent.parent

# 用户提供的搜索结果
user_provided_matches = {
    '广东粤泰科技有限公司': '揭阳市揭东区',
    '广东中烟工业有限责任公司': '广州市天河区',
    '广东中远海运重工有限公司': '中山市神湾镇',
    '广东创璟新材料科技有限公司': '江门市新会区',
    '广东海纳川生物科技股份有限公司': '惠州市惠阳区',
    '广东信华电器有限公司': '江门市蓬江区',
    '广东星联精密机械有限公司': '佛山市南海区',
    '广东创越电器有限公司': '江门市蓬江区',
    '广东恒中门业有限公司': '佛山市三水区',
    '广东力高尔电器有限公司': '江门市蓬江区',
    '广东龙力电器有限公司': '江门市蓬江区',
    '广东天启电器有限公司': '江门市蓬江区',
    '广东南振电器有限公司': '江门市蓬江区',
    '广东高博电器有限公司': '江门市蓬江区',
    '广东越美电器有限公司': '江门市蓬江区',
    '广东福王电器有限公司': '江门市蓬江区',
    '广东安博朗科技有限公司': '中山市黄圃镇',
    '广东洁鹏不锈钢有限公司': '潮州市潮安区',
    '广东泰顺金属科技有限公司': '潮州市潮安区',
    '广东环宇绿奥科技有限公司': '佛山市南海区',
    '广东宏卓塑料制品有限公司': '汕头市潮南区',
    '广东宏泰重工钢结构有限公司': '惠州市惠阳区',
    '广东富田高新科技有限公司': '深圳市龙岗区',
    '广东伊芝乐电器有限公司': '江门市蓬江区',
    '广东佑达电器有限公司': '江门市蓬江区',
    '广东群隆精密科技有限公司': '佛山市顺德区',
    '广东苏好电器有限公司': '江门市蓬江区',
    '广东裕昌食品有限公司': '汕尾市海丰县',
    '广东达隆食品有限公司': '汕头市龙湖区',
    '广东钻厨电器有限公司': '江门市蓬江区',
    '广东雅斯诺科技有限公司': '汕头市潮南区',
    '广东丽智电器有限公司': '江门市蓬江区',
    '广东丽诺新材料科技有限公司': '佛山市高明区',
    '广东九建钢材有限公司': '佛山市顺德区',
    '广东仲能新能源投资有限公司': '广州市天河区',
    '广东浩和建筑股份有限公司': '汕尾市海丰县',
    '广东恒顺康电子科技股份有限公司': '汕头市龙湖区',
    '广东新世纪涂印制罐有限公司': '汕头市龙湖区',
    '广东星空电器有限公司': '江门市蓬江区',
    '广东正浩印务有限公司': '汕头市龙湖区',
    '广东省高速公路有限公司台山分公司': '江门市台山市',
    '广州港集团有限公司': '广州市黄埔区',
    '广州环投环境服务有限公司': '广州市南沙区',
    '广州焙乐道食品有限公司': '广州市白云区',
    '广州南鑫药业有限公司': '广州市花都区',
    '广州城投充电科技有限公司': '广州市天河区',
    '广州万正企业孵化器有限公司': '广州市海珠区',
    '广州珠江新城能源有限公司': '广州市天河区',
    '广州铭杰置业有限公司': '广州市越秀区',
    '广州城投综合能源投资经营管理有限公司': '广州市天河区',
    '广州桑瑞通信设备有限公司': '广州市番禺区',
    '广州发展碧辟油品有限公司': '广州市南沙区',
    '广州国际企业孵化器有限公司': '广州市天河区',
    '广州智多洁日用品有限公司': '广州市白云区',
    '广州未霖好恒电新能源科技有限公司': '广州市黄埔区',
    '广州提艾提数字投资发展有限公司': '广州市天河区',
    '佛山华丰纺织有限公司': '佛山市禅城区',
    '佛山南方印染服饰有限公司': '佛山市顺德区',
    '佛山市创意新材料科技有限公司': '佛山市南海区',
    '佛山市名杰纺织有限公司': '佛山市高明区',
    '佛山市亮著金属制品有限公司': '佛山市三水区',
    '佛山市金海辉煌不锈钢有限公司': '佛山市南海区',
    '佛山市粤富不锈钢制品有限公司': '佛山市顺德区',
    '佛山市昶顺铝业有限公司': '佛山市南海区',
    '佛山市晖利普金属科技有限公司': '佛山市三水区',
    '国药集团汕头金石制药有限公司': '汕头市龙湖区',
    '汕头金石粉针剂有限公司': '汕头市龙湖区',
    '汕头市莱顺隆塑胶有限公司': '汕头市澄海区',
    '汕头市培钿玩具有限公司': '汕头市澄海区',
    '汕头市联成五金塑料有限公司': '汕头市金平区',
    '湛江市好信电器有限公司': '湛江市麻章区',
    '湛江市鑫多美电器有限公司': '湛江市坡头区',
    '湛江市粤美包装材料有限公司': '湛江市霞山区',
    '湛江市百德玻璃制品有限公司': '湛江市赤坎区',
    '湛江市乐为电器有限公司': '湛江市廉江市',
    '湛江市聚佳实业有限公司': '湛江市吴川市',
    '湛江喜得利电器有限公司': '湛江市雷州市',
    '湛江焕电科技有限公司': '湛江市徐闻县',
    '揭阳市旭泰不锈钢制品有限公司': '揭阳市榕城区',
    '揭阳市佳烨科技有限公司': '揭阳市揭东区',
    '揭阳市聚和实业有限公司': '揭阳市空港经济区',
    '揭阳市瑞兴塑料包装有限公司': '揭阳市普宁市',
    '揭阳市金顺发实业有限公司': '揭阳市惠来县',
    '揭阳市川野实业有限公司': '揭阳市揭西县',
    '揭阳市广钢不锈钢实业有限公司': '揭阳市榕城区',
    '揭阳市宏记冷库服务有限公司': '揭阳市蓝城区',
    '清远市鸿盛塑料科技有限公司': '清远市清城区',
    '清远市亿隆木制品有限公司': '清远市清新区',
    '清远港城樟港务有限公司': '清远市英德市',
    '澳威纸业（江门）有限公司': '江门市新会区',
    '江门市理翔物业管理有限公司': '江门市蓬江区',
    '江门市智丰汇能新能源科技有限公司': '江门市江海区',
    '惠州市金利丰科技有限公司': '惠州市仲恺高新区',
    '惠州市宏兴源精密部件有限公司': '惠州市大亚湾区',
    '云浮市骏驰新材料科技有限公司': '云浮市云城区',
    '云浮市光迅机动车充电有限公司': '云浮市新兴县',
    '阳江市焕光热处理有限公司': '阳江市阳东区',
    '阳江市铭德五金塑料制品有限公司': '阳江市江城区',
}

def get_temperature_regions():
    """获取气温数据中的所有区域"""
    print("读取气温数据文件...")
    df = pd.read_csv(project_root / 'hourly_temperature_2023_2025.csv', usecols=['address'])
    regions = sorted(df['address'].unique().tolist())
    print(f"找到 {len(regions)} 个有气温数据的区域")
    return regions

def normalize_company_name(name):
    """标准化企业名称（移除代码前缀）"""
    # 移除代码前缀，如"11093："、"AC16："等
    name = re.sub(r'^[A-Z0-9-]+：', '', name).strip()
    return name

def normalize_address(address):
    """标准化地址格式"""
    if pd.isna(address) or address == '不详':
        return None
    # 移除"（区不详）"标记
    address = address.replace('（区不详）', '').replace('(区不详)', '')
    return address.strip()

def match_address_to_temperature_region(company_address, temperature_regions):
    """将企业地址匹配到气温数据区域"""
    if not company_address or company_address == '不详':
        return None
    
    normalized_address = normalize_address(company_address)
    if not normalized_address:
        return None
    
    # 精确匹配
    for region in temperature_regions:
        if normalized_address in region or region in normalized_address:
            return region
    
    # 模糊匹配：提取城市和区
    city_match = re.match(r'^(.+?市)', normalized_address)
    if city_match:
        city = city_match.group(1)
        # 查找该城市下的所有区域
        city_regions = [r for r in temperature_regions if city in r]
        if city_regions:
            # 尝试匹配区名
            district_match = re.search(r'市(.+?区|.+?县|.+?市)', normalized_address)
            if district_match:
                district = district_match.group(1)
                for region in city_regions:
                    if district in region:
                        return region
            # 如果没有匹配到具体区，返回该城市的第一个区域（作为默认）
            return city_regions[0]
    
    return None

def find_nearest_region(company_address, temperature_regions):
    """为无法匹配的企业找到最近的有数据的区域"""
    if not company_address or company_address == '不详':
        return None
    
    normalized_address = normalize_address(company_address)
    if not normalized_address:
        return None
    
    # 提取城市
    city_match = re.match(r'^(.+?市)', normalized_address)
    if city_match:
        city = city_match.group(1)
        # 查找该城市下的所有区域
        city_regions = [r for r in temperature_regions if city in r]
        if city_regions:
            return city_regions[0]  # 返回第一个作为默认
    
    # 如果连城市都匹配不到，返回None
    return None

def main():
    print("=" * 60)
    print("建立企业与气温数据匹配关系")
    print("=" * 60)
    
    # 1. 获取气温数据中的所有区域
    temperature_regions = get_temperature_regions()
    
    # 2. 读取企业名称地址清单
    print("\n读取企业名称地址清单...")
    df_companies = pd.read_excel(project_root / '企业名称地址清单.xlsx')
    print(f"读取到 {len(df_companies)} 个企业")
    
    # 3. 建立匹配关系
    matches = []
    unknown_companies = []
    city_only_companies = []
    
    for idx, row in df_companies.iterrows():
        company_name = str(row['企业名称'])
        company_address = str(row['企业地址'])
        
        # 标准化企业名称
        normalized_name = normalize_company_name(company_name)
        
        # 检查用户提供的匹配
        matched_region = None
        if normalized_name in user_provided_matches:
            matched_region = user_provided_matches[normalized_name]
        else:
            # 尝试匹配地址
            matched_region = match_address_to_temperature_region(company_address, temperature_regions)
            
            # 如果无法匹配，尝试找最近区域
            if not matched_region:
                matched_region = find_nearest_region(company_address, temperature_regions)
        
        matches.append({
            '企业名称': company_name,
            '企业地址': company_address,
            '匹配气温区域': matched_region if matched_region else '未匹配',
            '匹配状态': '已匹配' if matched_region else ('市明确但区不详' if '（区不详）' in company_address or '(区不详)' in company_address else '地址不详')
        })
        
        if not matched_region:
            if '（区不详）' in company_address or '(区不详)' in company_address:
                city_only_companies.append({
                    '企业名称': company_name,
                    '企业地址': company_address
                })
            else:
                unknown_companies.append({
                    '企业名称': company_name,
                    '企业地址': company_address
                })
    
    # 4. 保存匹配结果
    df_matches = pd.DataFrame(matches)
    output_file = project_root / '企业气温数据匹配清单.xlsx'
    df_matches.to_excel(output_file, index=False, engine='openpyxl')
    print(f"\n企业气温数据匹配清单已保存到: {output_file}")
    
    # 5. 更新地址不详企业清单（包含市明确但区不详的）
    unknown_file = project_root / '地址不详企业清单.md'
    with open(unknown_file, 'w', encoding='utf-8') as f:
        f.write("# 地址不详企业清单\n\n")
        f.write("本清单包含无法从企业名称推断出完整地址的企业。\n\n")
        f.write(f"- **地址完全不详**：{len(unknown_companies)} 个\n")
        f.write(f"- **市明确但区不详**：{len(city_only_companies)} 个\n")
        f.write(f"- **总计**：{len(unknown_companies) + len(city_only_companies)} 个\n\n")
        f.write("---\n\n")
        
        if unknown_companies:
            f.write("## 地址完全不详企业\n\n")
            for i, company in enumerate(unknown_companies, 1):
                f.write(f"{i}. {company['企业名称']} - {company['企业地址']}\n")
            f.write("\n")
        
        if city_only_companies:
            f.write("## 市明确但区不详企业\n\n")
            for i, company in enumerate(city_only_companies, 1):
                f.write(f"{i}. {company['企业名称']} - {company['企业地址']}\n")
    
    print(f"地址不详企业清单已更新: {unknown_file}")
    
    # 6. 统计信息
    matched_count = sum(1 for m in matches if m['匹配气温区域'] != '未匹配')
    print("\n" + "=" * 60)
    print("匹配统计")
    print("=" * 60)
    print(f"总计企业数: {len(matches)}")
    print(f"已匹配气温数据: {matched_count} ({matched_count/len(matches)*100:.2f}%)")
    print(f"未匹配: {len(matches) - matched_count} ({(len(matches)-matched_count)/len(matches)*100:.2f}%)")
    print(f"  - 地址完全不详: {len(unknown_companies)}")
    print(f"  - 市明确但区不详: {len(city_only_companies)}")
    
    # 7. 按匹配状态统计
    status_count = defaultdict(int)
    for m in matches:
        status_count[m['匹配状态']] += 1
    
    print("\n按匹配状态统计:")
    for status, count in sorted(status_count.items(), key=lambda x: x[1], reverse=True):
        print(f"  {status}: {count}")

if __name__ == "__main__":
    main()
