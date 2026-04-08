#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
从企业名称中提取地址信息
"""
import re
import pandas as pd
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent.parent

# 广东省主要城市和区县列表（与根目录版本一致，此处省略重复常量，见根目录文件）
CITIES_DISTRICTS = {
    '广州': {'市辖区': ['荔湾区', '越秀区', '海珠区', '天河区', '白云区', '黄埔区', '番禺区', '花都区', '南沙区', '从化区', '增城区'], '关键词': ['广州', '穗']},
    '深圳': {'市辖区': ['罗湖区', '福田区', '南山区', '宝安区', '龙岗区', '盐田区', '龙华区', '坪山区', '光明区', '大鹏新区'], '关键词': ['深圳', '深', '鹏城']},
    '珠海': {'市辖区': ['香洲区', '斗门区', '金湾区'], '关键词': ['珠海']},
    '汕头': {'市辖区': ['龙湖区', '金平区', '濠江区', '潮阳区', '潮南区', '澄海区', '南澳县'], '关键词': ['汕头']},
    '佛山': {'市辖区': ['禅城区', '南海区', '顺德区', '高明区', '三水区'], '关键词': ['佛山', '禅城', '南海', '顺德', '高明', '三水']},
    '韶关': {'市辖区': ['武江区', '浈江区', '曲江区', '始兴县', '仁化县', '翁源县', '乳源瑶族自治县', '新丰县', '乐昌市', '南雄市'], '关键词': ['韶关', '乐昌', '南雄']},
    '湛江': {'市辖区': ['赤坎区', '霞山区', '坡头区', '麻章区', '遂溪县', '徐闻县', '廉江市', '雷州市', '吴川市'], '关键词': ['湛江', '廉江', '雷州', '吴川']},
    '肇庆': {'市辖区': ['端州区', '鼎湖区', '高要区', '广宁县', '怀集县', '封开县', '德庆县', '四会市'], '关键词': ['肇庆', '高要', '广宁', '怀集', '封开', '德庆', '四会']},
    '江门': {'市辖区': ['蓬江区', '江海区', '新会区', '台山市', '开平市', '鹤山市', '恩平市'], '关键词': ['江门', '台山', '开平', '鹤山', '恩平', '新会']},
    '茂名': {'市辖区': ['茂南区', '茂港区', '电白区', '高州市', '化州市', '信宜市'], '关键词': ['茂名', '高州', '化州', '信宜', '电白']},
    '惠州': {'市辖区': ['惠城区', '惠阳区', '博罗县', '惠东县', '龙门县'], '关键词': ['惠州', '惠城', '惠阳', '博罗', '惠东', '龙门']},
    '梅州': {'市辖区': ['梅江区', '梅县区', '大埔县', '丰顺县', '五华县', '平远县', '蕉岭县', '兴宁市'], '关键词': ['梅州', '梅县', '大埔', '丰顺', '五华', '平远', '蕉岭', '兴宁']},
    '汕尾': {'市辖区': ['城区', '海丰县', '陆河县', '陆丰市'], '关键词': ['汕尾', '海丰', '陆河', '陆丰']},
    '河源': {'市辖区': ['源城区', '紫金县', '龙川县', '连平县', '和平县', '东源县'], '关键词': ['河源', '紫金', '龙川', '连平', '和平', '东源']},
    '阳江': {'市辖区': ['江城区', '阳东区', '阳西县', '阳春市'], '关键词': ['阳江', '阳东', '阳西', '阳春']},
    '清远': {'市辖区': ['清城区', '清新区', '佛冈县', '阳山县', '连山壮族瑶族自治县', '连南瑶族自治县', '英德市', '连州市'], '关键词': ['清远', '清新', '佛冈', '阳山', '连山', '连南', '英德', '连州']},
    '东莞': {'市辖区': ['东莞市'], '关键词': ['东莞', '莞']},
    '中山': {'市辖区': ['中山市'], '关键词': ['中山']},
    '潮州': {'市辖区': ['湘桥区', '潮安区', '饶平县'], '关键词': ['潮州', '湘桥', '潮安', '饶平']},
    '揭阳': {'市辖区': ['榕城区', '揭东区', '揭西县', '惠来县', '普宁市'], '关键词': ['揭阳', '榕城', '揭东', '揭西', '惠来', '普宁']},
    '云浮': {'市辖区': ['云城区', '云安区', '新兴县', '郁南县', '罗定市'], '关键词': ['云浮', '云城', '云安', '新兴', '郁南', '罗定']}
}

def extract_address_from_company_name(company_name):
    """从企业名称中提取地址"""
    name = re.sub(r'^[A-Z0-9-]+：', '', company_name).strip()
    address = None
    matched_city = None
    matched_district = None
    for city, info in CITIES_DISTRICTS.items():
        city_keywords = info['关键词']
        city_matched = any(kw in name for kw in city_keywords)
        if city_matched:
            matched_city = city
            for district in info['市辖区']:
                if district in name:
                    matched_district = district
                    address = f'{city}市{district}'
                    break
            if not matched_district:
                for district in info['市辖区']:
                    district_key = district.replace('区', '').replace('市', '').replace('县', '').replace('自治县', '')
                    if district_key in name:
                        matched_district = district
                        address = f'{city}市{district}'
                        break
            if not matched_district:
                district_patterns = [
                    ('番禺区', ['番禺区', '番禺']), ('南沙区', ['南沙区', '南沙']), ('从化区', ['从化区', '从化']),
                    ('白云区', ['白云区', '白云']), ('天河区', ['天河区', '天河']), ('黄埔区', ['黄埔区', '黄埔']),
                    ('荔湾区', ['荔湾区', '荔湾']), ('越秀区', ['越秀区', '越秀']), ('海珠区', ['海珠区', '海珠']),
                    ('花都区', ['花都区', '花都']), ('增城区', ['增城区', '增城']), ('禅城区', ['禅城区', '禅城']),
                    ('南海区', ['南海区', '南海']), ('顺德区', ['顺德区', '顺德']), ('高明区', ['高明区', '高明']),
                    ('三水区', ['三水区', '三水']), ('澄海区', ['澄海区', '澄海']), ('龙湖区', ['龙湖区', '龙湖']),
                    ('金平区', ['金平区', '金平']), ('濠江区', ['濠江区', '濠江']), ('潮阳区', ['潮阳区', '潮阳']),
                    ('潮南区', ['潮南区', '潮南']), ('武江区', ['武江区', '武江']), ('浈江区', ['浈江区', '浈江']),
                    ('曲江区', ['曲江区', '曲江']), ('赤坎区', ['赤坎区', '赤坎']), ('霞山区', ['霞山区', '霞山']),
                    ('坡头区', ['坡头区', '坡头']), ('麻章区', ['麻章区', '麻章']), ('端州区', ['端州区', '端州']),
                    ('鼎湖区', ['鼎湖区', '鼎湖']), ('高要区', ['高要区', '高要']), ('蓬江区', ['蓬江区', '蓬江']),
                    ('江海区', ['江海区', '江海']), ('新会区', ['新会区', '新会']), ('茂南区', ['茂南区', '茂南']),
                    ('茂港区', ['茂港区', '茂港']), ('电白区', ['电白区', '电白']), ('惠城区', ['惠城区', '惠城']),
                    ('惠阳区', ['惠阳区', '惠阳']), ('梅江区', ['梅江区', '梅江']), ('梅县区', ['梅县区', '梅县']),
                    ('源城区', ['源城区', '源城']), ('江城区', ['江城区', '江城']), ('阳东区', ['阳东区', '阳东']),
                    ('清城区', ['清城区', '清城']), ('清新区', ['清新区', '清新']),
                ]
                for district_name, patterns in district_patterns:
                    if any(p in name for p in patterns):
                        matched_district = district_name
                        break
            if matched_district:
                address = f'{city}市{matched_district}'
            else:
                address = f'{city}市（区不详）'
            break
    if not address:
        address = '不详'
    return address


def main():
    print("=" * 60)
    print("提取企业地址")
    print("=" * 60)
    companies = []
    with open(project_root / '企业名称清单.md', 'r', encoding='utf-8') as f:
        lines = f.readlines()
        start_reading = False
        for line in lines:
            if '## 企业名称列表' in line:
                start_reading = True
                continue
            if start_reading:
                match = re.match(r'^\d+\.\s+(.+)$', line.strip())
                if match:
                    company_name = match.group(1).strip()
                    if not any(kw in company_name for kw in ['历史电量', '预测偏差', '总计', '个']):
                        companies.append(company_name)
    print(f"共读取 {len(companies)} 个企业名称")
    results = []
    unknown_companies = []
    print("\n开始提取地址...")
    for i, company in enumerate(companies, 1):
        address = extract_address_from_company_name(company)
        results.append({'序号': i, '企业名称': company, '企业地址': address})
        if address == '不详':
            unknown_companies.append(company)
        if i % 100 == 0:
            print(f"  已处理 {i}/{len(companies)} 个企业")
    df = pd.DataFrame(results)
    excel_file = project_root / '企业名称地址清单.xlsx'
    df.to_excel(excel_file, index=False, engine='openpyxl')
    print(f"\n企业名称地址清单已保存到: {excel_file}")
    md_file = project_root / '企业名称地址清单.md'
    with open(md_file, 'w', encoding='utf-8') as f:
        f.write("# 企业名称地址清单\n\n")
        f.write(f"本清单包含 {len(companies)} 个企业的名称和地址信息。\n\n")
        f.write(f"- 已识别地址：{len(companies) - len(unknown_companies)} 个\n")
        f.write(f"- 地址不详：{len(unknown_companies)} 个\n\n---\n\n## 企业名称地址列表\n\n")
        f.write("| 序号 | 企业名称 | 企业地址 |\n|------|----------|----------|\n")
        for row in results:
            f.write(f"| {row['序号']} | {row['企业名称'].replace('|', '\\|')} | {row['企业地址'].replace('|', '\\|')} |\n")
    print(f"企业名称地址清单（Markdown）已保存到: {md_file}")
    unknown_file = project_root / '地址不详企业清单.md'
    with open(unknown_file, 'w', encoding='utf-8') as f:
        f.write("# 地址不详企业清单\n\n")
        f.write(f"本清单包含无法从企业名称推断出地址的企业，共 {len(unknown_companies)} 个。\n\n---\n\n")
        for i, company in enumerate(unknown_companies, 1):
            f.write(f"{i}. {company}\n")
    print(f"地址不详企业清单已保存到: {unknown_file}")
    print("\n" + "=" * 60)
    print("统计信息")
    print("=" * 60)
    print(f"总计企业数: {len(companies)}")
    print(f"已识别地址: {len(companies) - len(unknown_companies)}")
    print(f"地址不详: {len(unknown_companies)}")
    print(f"识别率: {(len(companies) - len(unknown_companies)) / len(companies) * 100:.2f}%")
    city_stats = {}
    for row in results:
        if row['企业地址'] != '不详':
            m = re.match(r'^(.+?市)', row['企业地址'])
            if m:
                city_stats[m.group(1)] = city_stats.get(m.group(1), 0) + 1
    print("\n按城市分布（前10名）:")
    for city, count in sorted(city_stats.items(), key=lambda x: x[1], reverse=True)[:10]:
        print(f"  {city}: {count} 个")


if __name__ == "__main__":
    main()
